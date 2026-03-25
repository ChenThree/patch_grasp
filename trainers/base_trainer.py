"""Base trainer class for grasp prediction models.

Provides common training infrastructure including:
- Checkpoint saving/loading
- TensorBoard logging
- Learning rate scheduling
- Gradient clipping
"""

import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class BaseTrainer(ABC):
    """Abstract base class for all trainers.

    This class provides common training infrastructure and defines the interface
    that specific trainers must implement.

    Args:
        model: The neural network model to train
        optimizer: Optimizer for training
        scheduler: Learning rate scheduler (optional)
        device: Device to run training on ('cuda' or 'cpu')
        tb_writer: TensorBoard SummaryWriter (optional)
        grad_clip_max_norm: Maximum norm for gradient clipping (default: 5.0)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        device: str = 'cuda',
        tb_writer: Optional[Any] = None,
        grad_clip_max_norm: float = 5.0,
        world_size: int = 1,
        rank: int = 0
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.tb_writer = tb_writer
        self.grad_clip_max_norm = grad_clip_max_norm
        
        # Distributed training
        self.world_size = world_size
        self.rank = rank

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')

        logging.info(f'Initialized {self.__class__.__name__}')
        logging.info(f'  Device: {device}')
        logging.info(f'  World size: {world_size}, Rank: {rank}')
        logging.info(f'  Model parameters: {sum(p.numel() for p in model.parameters()):,}')
        if scheduler:
            logging.info(f'  Scheduler: {scheduler.__class__.__name__}')

    @abstractmethod
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch.

        Args:
            dataloader: Training data loader
            epoch: Current epoch number

        Returns:
            Dictionary of training metrics (loss, accuracy, etc.)
        """
        pass

    @abstractmethod
    def validate(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Validate for one epoch.

        Args:
            dataloader: Validation data loader
            epoch: Current epoch number

        Returns:
            Dictionary of validation metrics
        """
        pass

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 50,
        save_dir: str = './checkpoints',
        save_freq: int = 5
    ) -> None:
        """Full training loop.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            epochs: Number of epochs to train
            save_dir: Directory to save checkpoints
            save_freq: Save checkpoint every N epochs
        """
        os.makedirs(save_dir, exist_ok=True)

        for epoch in range(epochs):
            self.current_epoch = epoch
            logging.info(f'\n{"="*50}')
            logging.info(f'Epoch {epoch + 1}/{epochs}')
            logging.info(f'{"="*50}')

            # Train
            train_results = self.train_epoch(train_loader, epoch)
            self._log_scalars(train_results, epoch, prefix='train')

            # Validate
            if val_loader:
                val_results = self.validate(val_loader, epoch)
                self._log_scalars(val_results, epoch, prefix='val')

                # Save best model
                val_loss = val_results.get('loss', val_results.get('total_loss', float('inf')))
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(
                        os.path.join(save_dir, 'best_model.pth'),
                        epoch,
                        **val_results
                    )
                    logging.info(f'New best model saved (val_loss: {val_loss:.4f})')

            # Save periodic checkpoint
            if (epoch + 1) % save_freq == 0:
                self.save_checkpoint(
                    os.path.join(save_dir, f'checkpoint_epoch_{epoch + 1}.pth'),
                    epoch
                )

            # Step scheduler
            if self.scheduler:
                self.scheduler.step()
                lr = self.optimizer.param_groups[0]['lr']
                logging.info(f'Learning rate: {lr:.6f}')
                if self.tb_writer:
                    self.tb_writer.add_scalar('train/lr', lr, epoch)

        logging.info('\nTraining completed!')

    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        **kwargs
    ) -> None:
        """Save model checkpoint.

        In distributed training, only the main process (rank 0) saves checkpoints.

        Args:
            path: Path to save checkpoint
            epoch: Current epoch number
            **kwargs: Additional data to save (metrics, etc.)
        """
        if not self.is_main_process():
            return

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
        }

        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        checkpoint.update(kwargs)

        torch.save(checkpoint, path)
        logging.info(f'Checkpoint saved: {path}')

    def load_checkpoint(self, path: str, load_optimizer: bool = True) -> int:
        """Load model checkpoint.

        Args:
            path: Path to checkpoint file
            load_optimizer: Whether to load optimizer state

        Returns:
            Epoch number from checkpoint
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])

        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        epoch = checkpoint.get('epoch', 0)

        logging.info(f'Checkpoint loaded: {path} (epoch {epoch})')
        return epoch

    def _log_scalars(self, scalars: Dict[str, float], step: int, prefix: str = '') -> None:
        """Log scalars to TensorBoard.

        Args:
            scalars: Dictionary of scalar values
            step: Global step (usually epoch number)
            prefix: Prefix for metric names (e.g., 'train', 'val')
        """
        if not self.tb_writer:
            return

        for name, value in scalars.items():
            tag = f'{prefix}/{name}' if prefix else name
            self.tb_writer.add_scalar(tag, value, step)

    def _clip_gradients(self) -> float:
        """Clip gradients by norm.

        Returns:
            Total norm of gradients before clipping
        """
        total_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=self.grad_clip_max_norm
        )
        return total_norm.item()

    def _set_train_mode(self) -> None:
        """Set model to training mode."""
        self.model.train()

    def _set_eval_mode(self) -> None:
        """Set model to evaluation mode."""
        self.model.eval()

    def is_main_process(self) -> bool:
        """Check if this is the main process (rank 0).
        
        Used for DDP to ensure only main process performs certain operations
        like saving checkpoints and logging to tensorboard.
        
        Returns:
            True if rank 0, False otherwise
        """
        return self.rank == 0

    def barrier(self) -> None:
        """Synchronization barrier for distributed training.
        
        In single-process mode, this is a no-op.
        In DDP mode, this blocks until all processes reach this point.
        """
        if self.world_size > 1:
            import torch.distributed as dist
            dist.barrier()
