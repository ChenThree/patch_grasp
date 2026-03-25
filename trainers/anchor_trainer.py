"""Anchor-based trainer for grasp prediction.

This trainer handles anchor-based grasp prediction with:
- Anchor shifting for non-uniform anchor adaptation
- Two-stage network (anchornet for 2D, localnet for 6D)
- Multi-task loss (theta classification + offset regression)

Note: anchornet is loaded from checkpoint and frozen (not trained).
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .base_trainer import BaseTrainer


class AnchorTrainer(BaseTrainer):
    """Trainer for anchor-based grasp prediction models.

    Handles the two-stage architecture:
    - anchornet: 2D grasp detection (loaded from checkpoint, frozen)
    - localnet: 6D grasp prediction (trained)

    Supports anchor shifting for adaptive non-uniform anchor distribution.

    Args:
        localnet: Main network to train (PointMultiGraspNet or PatchMultiGraspNet)
        anchornet: 2D detection network (frozen, loaded from checkpoint)
        optimizer: Optimizer for localnet
        anchors: Dict with 'gamma' and 'beta' tensors
        criterion_theta: Loss function for theta/width prediction
        criterion_multi_cls: Loss function for multi-class classification
        scheduler: Learning rate scheduler (optional)
        device: Device to run training on
        tb_writer: TensorBoard SummaryWriter (optional)
        grad_clip_max_norm: Maximum norm for gradient clipping
        log_interval: Log every N batches
        shift_epoch: Number of epochs for anchor shifting (0 to disable)
        anchor_w: Anchor width in mm (default: 60)
        use_grl: Whether to use gradient reversal layer
    """

    def __init__(
        self,
        localnet: nn.Module,
        anchornet: nn.Module,
        optimizer: torch.optim.Optimizer,
        anchors: Dict[str, torch.Tensor],
        criterion_theta: Callable,
        criterion_multi_cls: Callable,
        scheduler: Optional[Any] = None,
        device: str = 'cuda',
        tb_writer: Optional[Any] = None,
        grad_clip_max_norm: float = 5.0,
        log_interval: int = 50,
        shift_epoch: int = 0,
        anchor_w: float = 60.0,
        use_grl: bool = False
    ):
        # Note: we only pass localnet to parent since anchornet is frozen
        super().__init__(
            model=localnet,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            tb_writer=tb_writer,
            grad_clip_max_norm=grad_clip_max_norm
        )

        self.localnet = self.model  # Alias for clarity
        self.anchornet = anchornet.to(device)
        self.anchors = {k: v.to(device) for k, v in anchors.items()}

        # Loss functions
        self.criterion_theta = criterion_theta
        self.criterion_multi_cls = criterion_multi_cls

        # Training config
        self.log_interval = log_interval
        self.shift_epoch = shift_epoch
        self.anchor_w = anchor_w
        self.use_grl = use_grl

        # Anchor shifting state
        self._shift_labels_buffer: List[torch.Tensor] = []
        self._shift_buffer_size = int(1e7)

        # Set anchornet to eval mode (frozen)
        self.anchornet.eval()
        for param in self.anchornet.parameters():
            param.requires_grad = False

        logging.info('Initialized AnchorTrainer')
        logging.info(f'  Anchor shifting epochs: {shift_epoch}')
        logging.info(f'  Anchor width: {anchor_w}mm')
        logging.info(f'  Anchornet: frozen (not trained)')

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        process_local_data_fn: Optional[Callable] = None
    ) -> Dict[str, float]:
        """Train for one epoch.

        Args:
            dataloader: Training data loader
            epoch: Current epoch number
            process_local_data_fn: Function to process local data
                (dataset-specific, should return:
                local_centers, local_patches, local_partialpcs,
                local_gtpcs, gg_labels, total_labels)

        Returns:
            Dictionary of training metrics
        """
        self._set_train_mode()

        # Metrics tracking
        epoch_metrics = {
            'loss': 0.0,
            'theta_loss': 0.0,
            'multi_cls_loss': 0.0,
            'offset_loss': 0.0,
            'domain_loss': 0.0,
            'reg_loss': 0.0,
            'cls_loss': 0.0,
            'width_loss': 0.0,
        }
        valid_center_num = 0
        total_center_num = 0
        batch_idx = 0

        for batch_data in dataloader:
            # Process batch - batch_data structure depends on collate_fn
            metrics = self._train_step(
                batch_data,
                epoch,
                process_local_data_fn
            )

            # Accumulate metrics
            for key, value in metrics.items():
                if key in epoch_metrics:
                    epoch_metrics[key] += value

            valid_center_num += metrics.get('valid_center_num', 0)
            total_center_num += metrics.get('total_center_num', 0)
            batch_idx += 1

        # Average metrics
        for key in epoch_metrics:
            epoch_metrics[key] /= max(batch_idx, 1)

        # Log valid center ratio
        if total_center_num > 0:
            epoch_metrics['valid_center_ratio'] = valid_center_num / total_center_num

        logging.info(
            f'Train Epoch {epoch + 1}: Loss={epoch_metrics["loss"]:.4f}, '
            f'Theta={epoch_metrics["theta_loss"]:.4f}, '
            f'Cls={epoch_metrics["multi_cls_loss"]:.4f}, '
            f'Offset={epoch_metrics["offset_loss"]:.4f}'
        )

        return epoch_metrics

    def _train_step(
        self,
        batch_data: Tuple,
        epoch: int,
        process_local_data_fn: Optional[Callable]
    ) -> Dict[str, float]:
        """Single training step.

        Args:
            batch_data: Raw batch data from dataloader
            epoch: Current epoch
            process_local_data_fn: Data processing function

        Returns:
            Metrics dict for this step
        """
        # Unpack batch (structure from collate_fn)
        # index, rgb, depth, workspace, data_list, camera_list = batch_data
        data_list = batch_data[-2] if len(batch_data) >= 2 else batch_data[0]
        camera_list = batch_data[-1] if len(batch_data) >= 1 else None

        # Process local data
        if process_local_data_fn is None:
            raise ValueError('process_local_data_fn must be provided')

        processed = process_local_data_fn(data_list)
        (local_centers, local_patches, local_partialpcs,
         local_gtpcs, gg_labels, total_labels) = processed

        # Move to device
        local_centers = local_centers.to(self.device)
        local_patches = local_patches.to(self.device)
        local_partialpcs = local_partialpcs.to(self.device) if local_partialpcs is not None else None
        local_gtpcs = local_gtpcs.to(self.device) if local_gtpcs is not None else None
        total_labels = total_labels.to(self.device)

        # Forward pass
        self.optimizer.zero_grad()

        outputs = self._forward_localnet(
            local_patches, local_partialpcs, local_gtpcs
        )

        (features, pred, offset, theta_cls,
         theta_offset, width_reg, source_cls) = outputs

        # Calculate valid centers
        total_center_num = len(gg_labels)
        valid_center_num = sum(1 for gg in gg_labels if len(gg) > 0)

        # Anchor shifting (only in early epochs)
        if epoch < self.shift_epoch:
            self._accumulate_for_anchor_shift(total_labels)

        # Compute losses
        theta_loss_dict = self.criterion_theta(
            theta_cls, theta_offset, width_reg,
            gg_labels, anchor_w=self.anchor_w
        )
        theta_loss = theta_loss_dict['loss']
        theta_losses = theta_loss_dict['losses']

        # Get grasp info from theta predictions
        with torch.no_grad():
            theta_cls_sigmoid = theta_cls.sigmoid().clamp(1e-6, 1 - 1e-6)
            theta_offset_clipped = theta_offset.clamp(-0.5, 0.5)
            # Convert to grasp angles for multi-cls loss
            grasp_info = self._extract_grasp_info(
                theta_cls_sigmoid, theta_offset_clipped, width_reg
            )

        multi_cls_loss, offset_loss = self.criterion_multi_cls(
            pred, offset, gg_labels, grasp_info, self.anchors
        )

        # Total loss
        loss = theta_loss + multi_cls_loss + offset_loss

        # Domain loss (if using GRL)
        domain_loss = 0.0
        if self.use_grl and source_cls is not None and camera_list is not None:
            domain_loss = self._compute_domain_loss(source_cls, camera_list)
            loss += domain_loss

        # Backward and optimize
        loss.backward()
        self._clip_gradients()
        self.optimizer.step()

        return {
            'loss': loss.item(),
            'theta_loss': theta_loss.item(),
            'multi_cls_loss': multi_cls_loss.item(),
            'offset_loss': offset_loss.item(),
            'domain_loss': domain_loss.item() if isinstance(domain_loss, torch.Tensor) else domain_loss,
            'reg_loss': theta_losses.get('reg_loss', 0),
            'cls_loss': theta_losses.get('cls_loss', 0),
            'width_loss': theta_losses.get('width_loss', 0),
            'valid_center_num': valid_center_num,
            'total_center_num': total_center_num,
        }

    def _forward_localnet(
        self,
        local_patches: torch.Tensor,
        local_partialpcs: Optional[torch.Tensor],
        local_gtpcs: Optional[torch.Tensor]
    ) -> Tuple:
        """Forward pass through localnet.

        Handles different input modes (patch_only, use_patchpc, etc.)
        """
        # This should be configured based on args
        # For now, assume standard mode with patches and point clouds
        if local_partialpcs is not None:
            features, pred, offset, theta_cls, theta_offset, width_reg = \
                self.localnet(local_partialpcs, local_patches)
        else:
            features, pred, offset, theta_cls, theta_offset, width_reg = \
                self.localnet(local_patches)

        source_cls = None
        return features, pred, offset, theta_cls, theta_offset, width_reg, source_cls

    def _extract_grasp_info(
        self,
        theta_cls: torch.Tensor,
        theta_offset: torch.Tensor,
        width_reg: torch.Tensor
    ) -> torch.Tensor:
        """Extract grasp angle info from theta predictions."""
        # Simplified version - actual implementation depends on get_thetas_widths
        # Returns: [B, 1] grasp angles
        batch_size = theta_cls.size(0)
        # Use argmax for classification
        theta_pred = theta_cls.argmax(dim=-1, keepdim=True).float()
        # Add offset
        theta_pred += theta_offset.gather(1, theta_pred.long())
        return theta_pred

    def _accumulate_for_anchor_shift(self, total_labels: torch.Tensor) -> None:
        """Accumulate labels for anchor shifting."""
        self._shift_labels_buffer.append(total_labels)

        # Check if buffer is full
        total_size = sum(len(l) for l in self._shift_labels_buffer)
        if total_size >= self._shift_buffer_size:
            self._perform_anchor_shift()

    def _perform_anchor_shift(self) -> None:
        """Perform anchor shifting based on accumulated labels."""
        from dataset.utils import shift_anchors

        all_labels = torch.cat(self._shift_labels_buffer, dim=0)

        old_gamma = self.anchors['gamma'].clone()
        old_beta = self.anchors['beta'].clone()

        self.anchors = shift_anchors(all_labels.cpu(), self.anchors)

        # Calculate shift error
        error = (old_gamma - self.anchors['gamma']).abs().sum()
        error += (old_beta - self.anchors['beta']).abs().sum()

        logging.info(f'Anchor shift error: {error:.5f}')

        # Clear buffer
        self._shift_labels_buffer = []

    def _compute_domain_loss(
        self,
        source_cls: torch.Tensor,
        camera_list: List[str]
    ) -> torch.Tensor:
        """Compute domain classification loss for GRL."""
        source_label = torch.tensor(
            [c == 'realsense' for c in camera_list],
            device=self.device
        )
        # Repeat for each center
        # Assuming source_cls is [B*num_centers, num_classes]
        # and we have batch_size cameras
        batch_size = len(camera_list)
        num_centers = source_cls.size(0) // batch_size
        source_label = source_label[:, None].repeat(1, num_centers).flatten()

        return F.cross_entropy(source_cls, source_label.long())

    def validate(
        self,
        dataloader: DataLoader,
        epoch: int,
        process_val_data_fn: Optional[Callable] = None
    ) -> Dict[str, float]:
        """Validate for one epoch.

        Args:
            dataloader: Validation data loader
            epoch: Current epoch number
            process_val_data_fn: Function to process validation data

        Returns:
            Dictionary of validation metrics
        """
        self._set_eval_mode()
        self.anchornet.eval()

        epoch_losses = []
        metrics = {
            'theta_loss': [],
            'multi_cls_loss': [],
            'offset_loss': [],
        }

        with torch.no_grad():
            for batch_data in dataloader:
                # Validation logic is complex and dataset-specific
                # For now, just compute losses
                if process_val_data_fn:
                    val_metrics = process_val_data_fn(
                        batch_data, self.localnet, self.anchornet, self.anchors
                    )
                    epoch_losses.append(val_metrics.get('loss', 0))
                    for key in metrics:
                        if key in val_metrics:
                            metrics[key].append(val_metrics[key])

        results = {
            'loss': np.mean(epoch_losses) if epoch_losses else 0,
        }
        for key, values in metrics.items():
            if values:
                results[key] = np.mean(values)

        logging.info(
            f'Val Epoch {epoch + 1}: Loss={results["loss"]:.4f}'
        )

        return results

    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        **kwargs
    ) -> None:
        """Save checkpoint including anchors."""
        checkpoint = {
            'epoch': epoch,
            'localnet_state_dict': self.localnet.state_dict(),
            'anchornet_state_dict': self.anchornet.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'anchors': self.anchors,
            'best_val_loss': self.best_val_loss,
        }

        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        checkpoint.update(kwargs)

        torch.save(checkpoint, path)
        logging.info(f'Checkpoint saved: {path}')
        logging.info(f'  Anchors: gamma={self.anchors["gamma"]}, beta={self.anchors["beta"]}')

    def load_checkpoint(self, path: str, load_optimizer: bool = True) -> int:
        """Load checkpoint including anchors."""
        checkpoint = torch.load(path, map_location=self.device)

        self.localnet.load_state_dict(checkpoint['localnet_state_dict'])
        self.anchornet.load_state_dict(checkpoint['anchornet_state_dict'])

        if 'anchors' in checkpoint:
            self.anchors = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in checkpoint['anchors'].items()
            }
            logging.info('Loaded anchors from checkpoint')

        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        epoch = checkpoint.get('epoch', 0)

        logging.info(f'Checkpoint loaded: {path} (epoch {epoch})')
        return epoch
