"""Example training script for DETR-style grasp prediction.

This script demonstrates how to train the UnifiedPatchMultiGraspNet with DETR head using the existing training
pipeline.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models.unified_graspnet import UnifiedPatchMultiGraspNet
from detr_train_utils import DETRTrainer, detr_loss_to_existing_format


def train_detr_epoch(model, train_data, optimizer, device='cuda'):
    """Train one epoch with DETR loss.

    This is a simplified example showing how to integrate DETR into the existing training loop.
    """
    model.train()
    trainer = DETRTrainer(model, device=device)

    total_loss = 0
    num_batches = 0

    for batch_data in tqdm(train_data, desc='Training DETR'):
        # Unpack batch (adjust based on your data loader)
        # Expected format from existing pipeline:
        patches, points, gg_labels = batch_data

        patches = patches.to(device)
        points = points.to(device)

        # Forward and loss
        optimizer.zero_grad()
        loss_dict, predictions = trainer.forward_loss(patches, points,
                                                      gg_labels)

        loss = loss_dict['total_loss']
        loss.backward()

        # Gradient clipping (important for Transformer training)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    avg_loss = total_loss / num_batches
    return avg_loss


def validate_detr(model, val_data, device='cuda'):
    """Validate DETR model."""
    model.eval()
    trainer = DETRTrainer(model, device=device)

    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch_data in tqdm(val_data, desc='Validation'):
            patches, points, gg_labels = batch_data

            patches = patches.to(device)
            points = points.to(device)

            loss_dict, _ = trainer.forward_loss(patches, points, gg_labels)
            total_loss += loss_dict['total_loss'].item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    return avg_loss


def main():
    """Main training function."""
    import argparse

    parser = argparse.ArgumentParser(description='Train DETR grasp model')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--feat-dim', type=int, default=256)
    parser.add_argument('--num-queries', type=int, default=32)
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--fusion',
                        type=str,
                        default='hyper_gmlp',
                        choices=['hyper_gmlp', 'perceiver', 'gated'])
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    # Create model with DETR head
    print('Creating model...')
    model = UnifiedPatchMultiGraspNet(
        k_cls=49,
        theta_k_cls=6,
        feat_dim=args.feat_dim,
        geometry_encoder='pointmlp',
        fusion_type=args.fusion,
        use_detr_head=True,
        detr_num_queries=args.num_queries,
        detr_group_size=args.group_size).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {num_params:,}')
    print(f'Total candidates: {args.num_queries * args.group_size}')

    # Optimizer (AdamW is recommended for Transformers)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                     T_max=args.epochs)

    # Note: You need to integrate with your existing data loader
    # For example:
    # from dataset.graspnet_dataset import GraspnetPointDataset
    # train_dataset = GraspnetPointDataset(...)
    # train_loader = torch.utils.data.DataLoader(
    #     train_dataset, batch_size=args.batch_size, shuffle=True
    # )

    print('\nNote: This is a template script.')
    print('Please integrate with your existing data loading pipeline.')
    print('\nKey integration points:')
    print('1. Replace localnet with UnifiedPatchMultiGraspNet')
    print('2. Use DETRTrainer for forward/loss computation')
    print('3. Adjust learning rate (DETR usually needs 1e-4)')
    print('4. Use gradient clipping (max_norm=5.0)')

    # Training loop template
    print('\n' + '=' * 60)
    print('Training loop template:')
    print('=' * 60)

    code_template = '''
# In your training script:

from models.unified_graspnet import UnifiedPatchMultiGraspNet
from detr_train_utils import DETRTrainer

# 1. Create model
localnet = UnifiedPatchMultiGraspNet(
    k_cls=49,
    feat_dim=256,
    use_detr_head=True,
    detr_num_queries=32,
    detr_group_size=4
)

# 2. Create trainer
trainer = DETRTrainer(localnet)

# 3. Training loop
for batch in train_loader:
    patches, points, gg_labels = batch

    optimizer.zero_grad()

    # Forward + loss
    loss_dict, predictions = trainer.forward_loss(
        patches, points, gg_labels
    )

    loss = loss_dict['total_loss']
    loss.backward()

    # Important: gradient clipping
    nn.utils.clip_grad_norm_(localnet.parameters(), 5.0)

    optimizer.step()
'''
    print(code_template)


if __name__ == '__main__':
    main()
