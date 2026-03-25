"""Training script for UnifiedPatchMultiGraspNet with DETR head.

This script integrates DETR-style grasp prediction with the existing training pipeline, providing a cleaner and more
modular implementation.
"""

import logging
from time import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from thop import clever_format, profile
from tqdm import tqdm

from dataset.graspnet_dataset import GraspnetPointDataset, PartGraspDataset
from models.anchornet import AnchorGraspNet
from models.unified_graspnet import UnifiedPatchMultiGraspNet
from detr_train_utils import DETRTrainer, detr_loss_to_existing_format
from train_utils import parse_args, prepare_torch, prepare_logger, get_optimizer, log_theta_loss


def validate_detr(epoch, anchornet, localnet, val_data, args):
    """Validate DETR model.

    Simplified validation function for DETR-based models.
    """
    anchornet.eval()
    localnet.eval()
    val_data.dataset.eval()

    results = {
        'loss': 0,
        'angle_loss': 0,
        'width_loss': 0,
        'offset_loss': 0,
        'conf_loss': 0,
    }

    trainer = DETRTrainer(localnet)
    batch_idx = 0

    with torch.no_grad():
        for batch_data in tqdm(val_data, desc='valid', ncols=80):
            # TODO: Implement validation logic similar to train_detr
            # This is a placeholder - needs to be adapted to your data format
            batch_idx += 1

    # Average results
    for key in results:
        results[key] /= batch_idx

    return results


def train_detr(epoch, localnet, train_data, optimizer, args):
    """Train one epoch with DETR loss.

    Args:
        epoch: Current epoch number
        localnet: UnifiedPatchMultiGraspNet with DETR head
        train_data: Training data loader
        optimizer: Optimizer
        args: Training arguments

    Returns:
        dict: Training results
    """
    localnet.train()
    trainer = DETRTrainer(localnet, device='cuda')

    results = {
        'loss': 0,
        'angle_loss': 0,
        'width_loss': 0,
        'offset_loss': 0,
        'conf_loss': 0,
    }

    optimizer.zero_grad()

    # Logging statistics
    sum_losses = {k: 0 for k in results.keys()}
    batch_idx = -1
    start = time()

    for idxs, _, _, _, data_list, camera_list in tqdm(train_data,
                                                      desc='train',
                                                      ncols=80):
        batch_idx += 1

        # Process local data (reuse existing pipeline)
        from dataset.pc_dataset_tools import process_local_data
        local_centers, local_patches, local_partialpcs, local_gtpcs, gg_labels, total_labels = process_local_data(
            data_list,
            args.group_num,
            args.center_num,
            mode='fps',
            aug_theta=args.aug_theta,
            aug_scale=args.aug_scale)

        # Prepare patches
        local_rgbs = local_patches[..., :3]
        local_xys = local_patches[..., 5:]
        if args.use_fullpc:
            local_zs = local_patches[..., 4:5]
        else:
            local_zs = local_patches[..., 3:4]
        if not args.use_vanilla_coord:
            local_xys *= local_zs
        local_patches = torch.cat([local_rgbs, local_xys, local_zs], -1)

        # Normalize space
        if args.norm_space:
            mask = (local_zs > 0)
            patch_centers = local_centers[:, None,
                                          None].expand(-1,
                                                       local_patches.shape[1],
                                                       local_patches.shape[2],
                                                       -1)
            local_patches[..., 3:] -= mask * patch_centers
            if args.use_vanilla_coord:
                local_patches[..., 3] /= args.anchor_w / 1e3
            else:
                local_patches[..., 3:] /= args.anchor_w / 1e3

        # Resize patches
        if args.patch_size != 64:
            local_patches = F.interpolate(local_patches.permute(0, 3, 1, 2),
                                          (args.patch_size, args.patch_size),
                                          mode='nearest').permute(0, 2, 3, 1)

        # Prepare point cloud input
        if args.use_fullpc:
            input_pcs = local_gtpcs
        elif args.use_patchpc:
            input_pcs = local_patches.view(len(local_patches), -1,
                                           6).contiguous()
        else:
            input_pcs = local_partialpcs

        # Forward and loss using DETRTrainer
        loss_dict, predictions = trainer.forward_loss(local_patches, input_pcs,
                                                      gg_labels)

        loss = loss_dict['total_loss']

        # Backward
        loss.backward()

        # Gradient clipping (important for DETR/Transformer)
        if batch_idx > 0 and batch_idx % args.step_cnt == 0:
            nn.utils.clip_grad_norm_(localnet.parameters(), max_norm=5.0)
            optimizer.step()
            optimizer.zero_grad()

        # Accumulate losses
        for key in results:
            if key in loss_dict:
                sum_losses[key] += loss_dict[key].item()
                results[key] += loss_dict[key].item()

        # Logging
        log_batch_cnt = 800 // args.batch_size
        if batch_idx > 0 and batch_idx % log_batch_cnt == 0:
            print('\n')
            logging.info(f'{log_batch_cnt} batches time: {time() - start:.2f}s')
            for para in optimizer.param_groups:
                logging.info(f'current lr: {para["lr"]:.7f}')
                break
            start = time()

            # Log individual losses
            for key, value in sum_losses.items():
                if key != 'loss':
                    logging.info(f'{key}: {value / log_batch_cnt:.4f}')

            # Reset
            sum_losses = {k: 0 for k in sum_losses.keys()}

    # Final averaging
    batch_idx += 1
    for key in results:
        results[key] /= batch_idx

    return results


def run_detr_training():
    """Main training function for DETR model."""
    args = parse_args()

    # Prepare training
    prepare_torch(args)
    if args.rank == 0 or args.world_size <= 1:
        tb, save_folder = prepare_logger(args)

    logging.info('Training UnifiedPatchMultiGraspNet with DETR head')
    logging.info(f'Feature dim: {args.embed_dim}')
    logging.info(f'Fusion type: {args.fusion_type}')
    logging.info(f'Anchor width: {args.anchor_w:.1f}')

    # Load Dataset
    logging.info('Loading Dataset...')
    from dataset.config import camera as default_camera

    sceneIds = list(range(args.scene_l, args.scene_r, args.scene_interval))
    Dataset = PartGraspDataset(args.camera,
                               args.scene_path,
                               args.local_data_path,
                               sceneIds,
                               args.all_points_num,
                               view_interval=args.view_interval)

    val_list = list(range(100, 190))
    Val_Dataset = GraspnetPointDataset(
        args.all_points_num,
        default_camera if args.camera == 'mix' else args.camera,
        args.dataset_path,
        args.scene_path,
        args.fullpc_path,
        args.gtdepth_path,
        args.local_data_path,
        val_list,
        noise=args.noise,
        sigma=args.sigma,
        min_dis=args.min_dis,
        ratio=args.ratio,
        anchor_k=args.anchor_k,
        anchor_z=args.anchor_z,
        anchor_w=args.anchor_w_hggd,
        grasp_count=args.grasp_count,
        output_size=(args.input_w, args.input_h),
        random_rotate=False,
        random_zoom=False,
        view_num=5)

    logging.info(f'Training size: {len(Dataset)}')
    logging.info(f'Validation size: {len(Val_Dataset)}')

    # Create network with DETR head
    logging.info('Loading Network...')

    # For DETR training, we don't need the anchor net (2D detection)
    # Assume we use pre-computed centers or ground truth
    # You can also load a pre-trained anchornet if needed

    localnet = UnifiedPatchMultiGraspNet(k_cls=args.anchor_num**2,
                                         theta_k_cls=args.theta_k_cls,
                                         feat_dim=args.embed_dim,
                                         anchor_w=args.anchor_w,
                                         geometry_encoder='pointmlp',
                                         fusion_type=args.fusion_type,
                                         use_detr_head=True,
                                         detr_num_queries=args.detr_num_queries,
                                         detr_group_size=args.detr_group_size)

    # Profile model
    x = torch.randn((48, 64, 64, 6), device='cuda')
    macs, params = clever_format(profile(localnet.cuda(), inputs=(x, x)),
                                 '%.3f')
    logging.info(f'MACs: {macs}, Parameters: {params}')

    localnet_params = sum(p.numel() for p in localnet.parameters()
                          if p.requires_grad)
    logging.info(f'Localnet parameters: {localnet_params:,}')

    # Optimizer - AdamW recommended for Transformers
    optimizer = optim.AdamW(localnet.parameters(),
                            lr=args.lr,
                            weight_decay=args.weight_decay if hasattr(
                                args, 'weight_decay') else 1e-4)

    # Cosine annealing scheduler (better for DETR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                     T_max=args.epochs,
                                                     eta_min=args.lr / 100)

    # Training loop
    best_loss = float('inf')

    for epoch in range(args.epochs):
        logging.info(f'\n{"="*50}')
        logging.info(f'Epoch {epoch + 1}/{args.epochs}')
        logging.info(f'{"="*50}')

        # Train
        train_results = train_detr(epoch, localnet, Dataset, optimizer, args)

        logging.info(f'Train Loss: {train_results["loss"]:.4f}')
        logging.info(f'  Angle Loss: {train_results["angle_loss"]:.4f}')
        logging.info(f'  Width Loss: {train_results["width_loss"]:.4f}')
        logging.info(f'  Offset Loss: {train_results["offset_loss"]:.4f}')
        logging.info(f'  Conf Loss: {train_results["conf_loss"]:.4f}')

        # Validate (implement as needed)
        # val_results = validate_detr(epoch, anchornet, localnet, Val_Dataset, args)

        # Save checkpoint
        if train_results['loss'] < best_loss:
            best_loss = train_results['loss']
            checkpoint = {
                'epoch': epoch,
                'local': localnet.state_dict(),
                'optimizer': optimizer.state_dict(),
                'args': args,
            }
            torch.save(checkpoint, f'{save_folder}/best_model.pth')
            logging.info(f'Saved best model (loss: {best_loss:.4f})')

        # Step scheduler
        scheduler.step()

    logging.info('Training completed!')


if __name__ == '__main__':
    # Add DETR-specific arguments to parse_args
    import argparse

    # First get default args
    args = parse_args()

    # Add DETR-specific args
    parser = argparse.ArgumentParser(parents=[argparse.ArgumentParser()])
    parser.add_argument('--fusion-type',
                        type=str,
                        default='hyper_gmlp',
                        choices=['hyper_gmlp', 'perceiver', 'gated'])
    parser.add_argument('--detr-num-queries', type=int, default=32)
    parser.add_argument('--detr-group-size', type=int, default=4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)

    # Merge with existing args
    detr_args = parser.parse_args()

    run_detr_training()
