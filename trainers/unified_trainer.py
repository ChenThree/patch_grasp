"""Unified trainer that can handle both Anchor-based and DETR-based models.

This trainer automatically detects the model type and applies the appropriate
training logic.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .base_trainer import BaseTrainer


class UnifiedTrainer(BaseTrainer):
    """Unified trainer for all grasp prediction models.

    Automatically detects whether the model uses DETR-style or anchor-based
    prediction and applies the appropriate training logic.

    Args:
        model: The grasp model (UnifiedPatchMultiGraspNet or similar)
        optimizer: Optimizer for training
        scheduler: Learning rate scheduler (optional)
        device: Device to run training on
        tb_writer: TensorBoard SummaryWriter (optional)
        grad_clip_max_norm: Maximum norm for gradient clipping
        log_interval: Log every N batches
        det_criterion: DETR loss criterion (required for DETR models)
        anchor_criterion: Anchor-based loss criterion (required for anchor models)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        device: str = 'cuda',
        tb_writer: Optional[Any] = None,
        grad_clip_max_norm: float = 5.0,
        log_interval: int = 50,
        det_criterion: Optional[nn.Module] = None,
        anchor_criterion: Optional[nn.Module] = None
    ):
        super().__init__(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            tb_writer=tb_writer,
            grad_clip_max_norm=grad_clip_max_norm
        )

        # Detect model type
        self.is_detr = self._detect_detr_model(model)
        self.det_criterion = det_criterion.to(device) if det_criterion else None
        self.anchor_criterion = anchor_criterion.to(device) if anchor_criterion else None
        self.log_interval = log_interval

        if self.is_detr:
            logging.info('Detected DETR model - using Hungarian matching training')
            if not self.det_criterion:
                logging.warning('DETR criterion not provided, training may fail')
        else:
            logging.info('Detected anchor-based model - using traditional training')
            if not self.anchor_criterion:
                logging.warning('Anchor criterion not provided, training may fail')

    def _detect_detr_model(self, model: nn.Module) -> bool:
        """Detect if model uses DETR-style prediction."""
        # Check for DETR-specific attributes
        if hasattr(model, 'use_detr_head'):
            return model.use_detr_head
        if hasattr(model, 'grasp_head'):
            head = model.grasp_head
            head_class = head.__class__.__name__.lower()
            return 'detr' in head_class
        return False

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch with automatic model type detection."""
        if self.is_detr:
            return self._train_detr_epoch(dataloader, epoch)
        else:
            return self._train_anchor_epoch(dataloader, epoch)

    def validate(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Validate with automatic model type detection."""
        if self.is_detr:
            return self._validate_detr(dataloader, epoch)
        else:
            return self._validate_anchor(dataloader, epoch)

    # ==================== DETR Training ====================

    def _train_detr_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train DETR model for one epoch."""
        self._set_train_mode()
        epoch_losses = []
        epoch_metrics = {}

        for batch_idx, batch in enumerate(dataloader):
            # Prepare data
            patches, points, targets = self._prepare_batch(batch)

            # Forward pass
            self.optimizer.zero_grad()
            predictions = self._forward_model(patches, points)

            # Compute loss
            loss_dict = self.det_criterion(predictions, targets)
            loss = loss_dict['total_loss']

            # Backward pass
            loss.backward()
            grad_norm = self._clip_gradients()
            self.optimizer.step()

            # Record metrics
            epoch_losses.append(loss.item())
            self._accumulate_metrics(epoch_metrics, loss_dict)

            # Log
            if (batch_idx + 1) % self.log_interval == 0:
                self._log_batch(epoch, batch_idx, len(dataloader), loss_dict, grad_norm)

            self.global_step += 1

        return self._aggregate_metrics(epoch_losses, epoch_metrics)

    def _validate_detr(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Validate DETR model."""
        self._set_eval_mode()
        epoch_losses = []
        epoch_metrics = {}

        with torch.no_grad():
            for batch in dataloader:
                patches, points, targets = self._prepare_batch(batch)
                predictions = self._forward_model(patches, points)
                loss_dict = self.det_criterion(predictions, targets)

                epoch_losses.append(loss_dict['total_loss'].item())
                self._accumulate_metrics(epoch_metrics, loss_dict)

        return self._aggregate_metrics(epoch_losses, epoch_metrics)

    # ==================== Anchor-based Training ====================

    def _train_anchor_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train anchor-based model for one epoch."""
        self._set_train_mode()
        epoch_losses = []

        for batch_idx, batch in enumerate(dataloader):
            patches, points, labels = self._prepare_anchor_batch(batch)

            self.optimizer.zero_grad()
            predictions = self._forward_model(patches, points)

            loss = self.anchor_criterion(predictions, labels)

            loss.backward()
            grad_norm = self._clip_gradients()
            self.optimizer.step()

            epoch_losses.append(loss.item())

            if (batch_idx + 1) % self.log_interval == 0:
                logging.info(
                    f'Epoch [{epoch + 1}] Batch [{batch_idx + 1}/{len(dataloader)}] '
                    f'Loss: {loss.item():.4f}'
                )

            self.global_step += 1

        avg_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0
        return {'loss': avg_loss, 'total_loss': avg_loss}

    def _validate_anchor(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Validate anchor-based model."""
        self._set_eval_mode()
        epoch_losses = []

        with torch.no_grad():
            for batch in dataloader:
                patches, points, labels = self._prepare_anchor_batch(batch)
                predictions = self._forward_model(patches, points)
                loss = self.anchor_criterion(predictions, labels)
                epoch_losses.append(loss.item())

        avg_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0
        return {'loss': avg_loss, 'total_loss': avg_loss}

    # ==================== Helper Methods ====================

    def _prepare_batch(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, List[Dict]]:
        """Prepare batch for DETR training."""
        patches = batch.get('patches')
        if patches is not None:
            patches = patches.to(self.device)

        points = batch['points'].to(self.device)
        targets = self._prepare_targets(batch)

        return patches, points, targets

    def _prepare_anchor_batch(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Prepare batch for anchor-based training."""
        patches = batch.get('patches')
        if patches is not None:
            patches = patches.to(self.device)

        points = batch['points'].to(self.device)

        # Combine labels into single tensor
        if 'grasp_labels' in batch:
            labels = batch['grasp_labels'].to(self.device)
        else:
            # Stack angle, width, depth
            labels = torch.stack([
                batch['angles'],
                batch['widths'],
                batch['depths']
            ], dim=-1).to(self.device)

        return patches, points, labels

    def _forward_model(
        self,
        patches: Optional[torch.Tensor],
        points: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass with model type handling."""
        try:
            if patches is not None:
                return self.model(patches, points)
            else:
                return self.model(points)
        except TypeError:
            # Some models only take points
            return self.model(points)

    def _prepare_targets(self, batch: Dict[str, torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
        """Prepare target dictionaries for DETR loss."""
        batch_size = batch['points'].size(0)
        targets = []

        for i in range(batch_size):
            target = {}

            if 'grasp_labels' in batch:
                labels = batch['grasp_labels'][i]
                valid_mask = labels[:, 0] >= 0  # Assuming -1 is invalid
                valid_labels = labels[valid_mask]

                if len(valid_labels) > 0:
                    target['angles'] = valid_labels[:, 0].to(self.device)
                    target['widths'] = valid_labels[:, 1].to(self.device)
                    if valid_labels.size(1) > 2:
                        target['depths'] = valid_labels[:, 2].to(self.device)
                else:
                    target['angles'] = torch.tensor([], device=self.device)
                    target['widths'] = torch.tensor([], device=self.device)
            else:
                for key in ['angles', 'widths', 'depths', 'offsets']:
                    if key in batch:
                        target[key] = batch[key][i].to(self.device)

            targets.append(target)

        return targets

    def _accumulate_metrics(
        self,
        epoch_metrics: Dict[str, List[float]],
        loss_dict: Dict[str, torch.Tensor]
    ) -> None:
        """Accumulate metrics from loss dictionary."""
        for key, value in loss_dict.items():
            if isinstance(value, torch.Tensor):
                if key not in epoch_metrics:
                    epoch_metrics[key] = []
                epoch_metrics[key].append(value.item())

    def _aggregate_metrics(
        self,
        epoch_losses: List[float],
        epoch_metrics: Dict[str, List[float]]
    ) -> Dict[str, float]:
        """Aggregate metrics over epoch."""
        results = {
            'loss': sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0,
            'total_loss': sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0,
        }
        for key, values in epoch_metrics.items():
            if values:
                results[key] = sum(values) / len(values)
        return results

    def _log_batch(
        self,
        epoch: int,
        batch_idx: int,
        total_batches: int,
        loss_dict: Dict[str, torch.Tensor],
        grad_norm: float
    ) -> None:
        """Log batch progress."""
        msg = f'Epoch [{epoch + 1}] Batch [{batch_idx + 1}/{total_batches}] '
        msg += f'Loss: {loss_dict["total_loss"].item():.4f} '

        if 'angle_loss' in loss_dict:
            msg += f'(Angle: {loss_dict["angle_loss"].item():.4f}, '
        if 'width_loss' in loss_dict:
            msg += f'Width: {loss_dict["width_loss"].item():.4f}) '
        if 'match_ratio' in loss_dict:
            msg += f'Match: {loss_dict["match_ratio"].item():.2f}'

        logging.info(msg)
