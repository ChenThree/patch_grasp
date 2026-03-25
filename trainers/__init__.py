"""Training utilities for PatchGrasp.

This module provides trainer classes for different model architectures:
- BaseTrainer: Abstract base class for all trainers
- AnchorTrainer: For anchor-based grasp prediction (two-stage: 2D + 6D)
- DETRTrainer: For DETR-style grasp prediction models
- UnifiedTrainer: Auto-detects model type and uses appropriate trainer

Example usage (DETR):
    from trainers import DETRTrainer
    from models.detr_head import DETRGraspLoss
    
    trainer = DETRTrainer(
        model=model,
        optimizer=optimizer,
        criterion=DETRGraspLoss()
    )
    trainer.train(train_loader, val_loader, epochs=50)

Example usage (Anchor-based):
    from trainers import AnchorTrainer
    
    trainer = AnchorTrainer(
        localnet=localnet,          # Trainable 6D network
        anchornet=anchornet,        # Frozen 2D network (from checkpoint)
        optimizer=optimizer,
        anchors=anchors,            # Dict with 'gamma' and 'beta'
        criterion_theta=compute_theta_width_loss,
        criterion_multi_cls=compute_multicls_loss,
        shift_epoch=5               # Enable anchor shifting for 5 epochs
    )
    trainer.train(train_loader, val_loader, epochs=50)

Example usage (Unified - auto detection):
    from trainers import UnifiedTrainer
    
    trainer = UnifiedTrainer(
        model=model,  # Automatically detects DETR vs Anchor
        optimizer=optimizer,
        det_criterion=DETRGraspLoss(),  # For DETR models
        anchor_criterion=...             # For anchor models
    )
"""

from .anchor_trainer import AnchorTrainer
from .base_trainer import BaseTrainer
from .detr_trainer import DETRTrainer
from .unified_trainer import UnifiedTrainer

__all__ = ['BaseTrainer', 'AnchorTrainer', 'DETRTrainer', 'UnifiedTrainer']
