"""DETR-specific trainer for grasp prediction.

This trainer handles DETR-style grasp prediction with Hungarian matching.
"""

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .base_trainer import BaseTrainer


class DETRTrainer(BaseTrainer):
    """Trainer for DETR-based grasp prediction models.

    Args:
        model: The DETR grasp model
        optimizer: Optimizer for training
        criterion: Loss function (typically DETRGraspLoss)
        scheduler: Learning rate scheduler (optional)
        device: Device to run training on
        tb_writer: TensorBoard SummaryWriter (optional)
        grad_clip_max_norm: Maximum norm for gradient clipping
        log_interval: Log every N batches
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        scheduler: Optional[Any] = None,
        device: str = 'cuda',
        tb_writer: Optional[Any] = None,
        grad_clip_max_norm: float = 5.0,
        log_interval: int = 50
    ):
        super().__init__(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            tb_writer=tb_writer,
            grad_clip_max_norm=grad_clip_max_norm
        )
        self.criterion = criterion.to(device)
        self.log_interval = log_interval

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch.

        Args:
            dataloader: Training data loader
            epoch: Current epoch number

        Returns:
            Dictionary of training metrics
        """
        self._set_train_mode()
        epoch_losses = []
        epoch_metrics = {
            'angle_loss': [],
            'width_loss': [],
            'offset_loss': [],
            'conf_loss': [],
            'match_ratio': []
        }

        for batch_idx, batch in enumerate(dataloader):
            # Move data to device
            patches = batch['patches'].to(self.device) if 'patches' in batch else None
            points = batch['points'].to(self.device)
            targets = self._prepare_targets(batch)

            # Forward pass
            self.optimizer.zero_grad()

            try:
                predictions = self.model(patches, points)
            except TypeError:
                # Model might only take points
                predictions = self.model(points)

            # Compute loss
            loss_dict = self.criterion(predictions, targets)
            loss = loss_dict['total_loss']

            # Backward pass
            loss.backward()

            # Gradient clipping
            grad_norm = self._clip_gradients()

            # Optimizer step
            self.optimizer.step()

            # Record metrics
            epoch_losses.append(loss.item())
            for key in epoch_metrics:
                if key in loss_dict:
                    epoch_metrics[key].append(loss_dict[key].item())

            # Logging
            if (batch_idx + 1) % self.log_interval == 0:
                logging.info(
                    f'Epoch [{epoch + 1}] Batch [{batch_idx + 1}/{len(dataloader)}] '
                    f'Loss: {loss.item():.4f} '
                    f'(Angle: {loss_dict.get("angle_loss", 0):.4f}, '
                    f'Width: {loss_dict.get("width_loss", 0):.4f})'
                )

            self.global_step += 1

        # Aggregate metrics
        results = {
            'loss': sum(epoch_losses) / len(epoch_losses),
            'total_loss': sum(epoch_losses) / len(epoch_losses),
        }
        for key, values in epoch_metrics.items():
            if values:
                results[key] = sum(values) / len(values)

        logging.info(
            f'Train Epoch {epoch + 1}: Loss={results["loss"]:.4f}, '
            f'Match Ratio={results.get("match_ratio", 0):.3f}'
        )

        return results

    def validate(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Validate for one epoch.

        Args:
            dataloader: Validation data loader
            epoch: Current epoch number

        Returns:
            Dictionary of validation metrics
        """
        self._set_eval_mode()
        epoch_losses = []
        epoch_metrics = {
            'angle_loss': [],
            'width_loss': [],
            'offset_loss': [],
            'conf_loss': [],
            'match_ratio': []
        }

        with torch.no_grad():
            for batch in dataloader:
                # Move data to device
                patches = batch['patches'].to(self.device) if 'patches' in batch else None
                points = batch['points'].to(self.device)
                targets = self._prepare_targets(batch)

                # Forward pass
                try:
                    predictions = self.model(patches, points)
                except TypeError:
                    predictions = self.model(points)

                # Compute loss
                loss_dict = self.criterion(predictions, targets)
                loss = loss_dict['total_loss']

                # Record metrics
                epoch_losses.append(loss.item())
                for key in epoch_metrics:
                    if key in loss_dict:
                        epoch_metrics[key].append(loss_dict[key].item())

        # Aggregate metrics
        results = {
            'loss': sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0,
            'total_loss': sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0,
        }
        for key, values in epoch_metrics.items():
            if values:
                results[key] = sum(values) / len(values)

        logging.info(
            f'Val Epoch {epoch + 1}: Loss={results["loss"]:.4f}, '
            f'Match Ratio={results.get("match_ratio", 0):.3f}'
        )

        return results

    def _prepare_targets(self, batch: Dict[str, torch.Tensor]) -> list:
        """Prepare targets for DETR loss computation.

        Args:
            batch: Batch dictionary containing labels

        Returns:
            List of target dictionaries for each sample
        """
        batch_size = batch['points'].size(0)
        targets = []

        for i in range(batch_size):
            target = {}

            # Extract grasp labels for this sample
            if 'grasp_labels' in batch:
                labels = batch['grasp_labels'][i]
                # Filter valid grasps (assuming -1 or 0 indicates invalid)
                valid_mask = labels[:, 0] >= 0
                valid_labels = labels[valid_mask]

                if len(valid_labels) > 0:
                    # Assuming format: [angle, width, depth, ...]
                    target['angles'] = valid_labels[:, 0]
                    target['widths'] = valid_labels[:, 1]
                    if valid_labels.size(1) > 2:
                        target['offsets'] = valid_labels[:, 2]
                else:
                    target['angles'] = torch.tensor([], device=self.device)
                    target['widths'] = torch.tensor([], device=self.device)
                    target['offsets'] = torch.tensor([], device=self.device)
            else:
                # Alternative: separate angle/width/depth keys
                for key in ['angles', 'widths', 'offsets', 'depths']:
                    if key in batch:
                        target[key] = batch[key][i].to(self.device)

            targets.append(target)

        return targets
