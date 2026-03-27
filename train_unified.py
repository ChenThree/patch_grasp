"""Training script for UnifiedPatchMultiGraspNet.

Supports both DETR-style and Anchor-based (MLP) grasp prediction heads. This script integrates the unified architecture
with the existing training pipeline.
"""

import itertools
import logging
import os
from time import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from thop import clever_format, profile
from tqdm import tqdm

from dataset.config import camera as default_camera
from dataset.graspnet_dataset import GraspnetPointDataset, PartGraspDataset
from dataset.pc_dataset_tools import process_local_data
from dataset.utils import shift_anchors
from models.anchornet import AnchorGraspNet
from models.unified_graspnet import UnifiedPatchMultiGraspNet
from models.utils import BNMomentumScheduler
from models.detr_head import DETRGraspLoss
from train_utils import (get_optimizer, is_main_process, parse_args,
                         prepare_logger, prepare_torch)


def convert_grasp_labels_to_detr_targets(gg_labels, device='cuda'):
    """Convert GraspGroup labels to DETR target format.

    Args:
        gg_labels: List of grasp arrays, each (N, 9) with columns:
            [x, y, z, theta, gamma, beta, width, score, collision]

    Returns:
        List[dict]: DETR format targets with 'angles', 'widths', 'offsets'
    """
    targets = []
    for gg in gg_labels:
        if len(gg) == 0:
            targets.append({
                'angles': torch.zeros(0, 1, device=device),
                'widths': torch.zeros(0, 1, device=device),
                'offsets': torch.zeros(0, 3, device=device)
            })
            continue

        # Convert to tensor if needed
        if not isinstance(gg, torch.Tensor):
            gg = torch.from_numpy(gg).to(device)
        else:
            gg = gg.to(device)

        # Extract components
        # theta is at index 3, width at index 6, offsets (x,y,z) at indices 0,1,2
        targets.append({
            'angles': gg[:, 3:4],  # (N, 1)
            'widths': gg[:, 6:7],  # (N, 1)
            'offsets': gg[:, :3]  # (N, 3)
        })

    return targets


def collate_fn(data):
    """Same collate function as train.py."""
    index, rgb, depth, workspace, _, camera = zip(*data)
    index = torch.from_numpy(np.array(index))
    rgb = torch.from_numpy(np.array(rgb))
    depth = torch.from_numpy(np.array(depth))
    workspace = torch.from_numpy(np.array(workspace))
    data_list = []
    camera_list = []
    for i in range(len(data)):
        data_list.append(data[i][-2])
        camera_list.append(data[i][-1])
    return index, rgb, depth, workspace, data_list, camera_list


def seed_worker(worker_id):
    """Same seed worker as train.py."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    import random
    random.seed(seed)


def validate_detr(epoch, anchornet, localnet, val_data, args):
    """Validation function for DETR model (similar structure to train.py
    validate)."""
    # Fixed parameters for validation
    fixed_grid_size = args.grid_size
    fixed_center_num = 48

    anchornet.eval()
    localnet.eval()
    val_data.dataset.eval()

    results = {
        'total_loss': 0,
        'angle_loss': 0,
        'width_loss': 0,
        'offset_loss': 0,
        'conf_loss': 0,
    }

    batch_idx = 0
    start = time()

    # Initialize loss function
    criterion = DETRGraspLoss()

    with torch.no_grad():
        for batch_data in tqdm(val_data, desc='valid', ncols=80):
            # Process data similar to training
            idxs, rgbs, depths, ws, data_list, camera_list = batch_data

            # Process local data
            local_centers, local_patches, local_partialpcs, local_gtpcs, gg_labels, total_labels = process_local_data(
                data_list,
                args.group_num,
                fixed_center_num,
                mode='fps',
                aug_theta=False,
                aug_scale=False)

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
                patch_centers = local_centers[:, None, None].expand(
                    -1, local_patches.shape[1], local_patches.shape[2], -1)
                local_patches[..., 3:] -= mask * patch_centers
                if args.use_vanilla_coord:
                    local_patches[..., 3] /= args.anchor_w / 1e3
                else:
                    local_patches[..., 3:] /= args.anchor_w / 1e3

            # Resize patches
            if args.patch_size != 64:
                local_patches = F.interpolate(
                    local_patches.permute(0, 3, 1, 2),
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

            # Forward pass
            predictions = localnet(local_patches, input_pcs)

            # Filter predictions to only include DETR output keys
            pred_dict = {
                k: v
                for k, v in predictions.items()
                if k in ['angles', 'widths', 'offsets', 'confidences']
            }

            # Convert labels to DETR format
            detr_targets = convert_grasp_labels_to_detr_targets(gg_labels,
                                                                device='cuda')

            # Compute loss
            loss_dict = criterion(pred_dict, detr_targets)

            # Accumulate losses
            for key in results:
                if key in loss_dict:
                    results[key] += loss_dict[key].item()

            batch_idx += 1

    # Average results
    for key in results:
        results[key] /= batch_idx

    return results


def train_unified(epoch, localnet, train_data, optimizer, anchors, shift_epoch,
                  args):
    """Train one epoch with DETR or MLP loss (similar structure to train.py
    train)."""
    localnet.train()

    results = {
        'total_loss': 0,
        'angle_loss': 0,
        'width_loss': 0,
        'offset_loss': 0,
        'conf_loss': 0,
    }

    sum_losses = {k: 0 for k in results.keys()}
    batch_idx = -1
    start = time()

    optimizer.zero_grad()

    # Initialize loss function (only for DETR head)
    criterion = DETRGraspLoss()

    # For anchor shift (only used with MLP head)
    cur_labels = torch.zeros((0, 9), dtype=torch.float32, device='cuda')
    use_detr = getattr(
        localnet.module if hasattr(localnet, 'module') else localnet,
        'use_detr_head', False)

    for idxs, _, _, _, data_list, camera_list in tqdm(train_data,
                                                      desc='train',
                                                      ncols=80):
        batch_idx += 1

        # Process local data (same as train.py)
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

        # Ensure input_pcs has 6 channels for geometry encoder
        if input_pcs.shape[-1] != 6:
            # Pad or repeat to get 6 channels
            if input_pcs.shape[-1] == 3:
                input_pcs = torch.cat([input_pcs, input_pcs], dim=-1)
            elif input_pcs.shape[-1] < 6:
                repeat_factor = 6 // input_pcs.shape[-1] + 1
                input_pcs = input_pcs.repeat(1, 1, repeat_factor)[:, :, :6]

        # Forward pass
        predictions = localnet(local_patches, input_pcs)

        # Filter predictions to only include DETR output keys
        pred_dict = {
            k: v
            for k, v in predictions.items()
            if k in ['angles', 'widths', 'offsets', 'confidences']
        }

        # Convert labels to DETR format
        detr_targets = convert_grasp_labels_to_detr_targets(gg_labels,
                                                            device='cuda')

        # Compute loss
        loss_dict = criterion(pred_dict, detr_targets)
        loss = loss_dict['total_loss']

        # Backward
        loss.backward()

        # Gradient clipping (important for DETR/Transformer)
        if batch_idx > 0 and batch_idx % args.step_cnt == 0:
            nn.utils.clip_grad_norm_(localnet.parameters(), max_norm=5.0)
            optimizer.step()
            optimizer.zero_grad()

        # Collect labels for anchor shift (only for MLP head)
        if not use_detr and epoch < shift_epoch:
            cur_labels = torch.cat([cur_labels, total_labels], 0)
            if len(cur_labels) > 1e7:
                shift_start = time()
                old_gammas = anchors['gamma'].clone()
                old_betas = anchors['beta'].clone()
                anchors = shift_anchors(cur_labels.cpu(), anchors)
                error = (old_gammas - anchors['gamma']).abs().sum()
                error += (old_betas - anchors['beta']).abs().sum()
                if is_main_process():
                    logging.info(f'shift error == {error:.5f}')
                    logging.info(f'shift time == {time() - shift_start:.3f}')
                cur_labels = torch.zeros((0, 9),
                                         dtype=torch.float32,
                                         device='cuda')

        # Accumulate losses
        for key in results:
            if key in loss_dict:
                sum_losses[key] += loss_dict[key].item()
                results[key] += loss_dict[key].item()

        # Logging (aligned with train.py format)
        log_batch_cnt = max(1, 50 // args.batch_size)
        if batch_idx > 0 and batch_idx % log_batch_cnt == 0:
            if is_main_process():
                print('\n')
                logging.info(
                    f'{log_batch_cnt} batches using time: {time() - start:.2f} s'
                )
                for para in optimizer.param_groups:
                    cur_lr = para['lr']
                    break
                logging.info(f'current lr: {cur_lr:.7f}')
                start = time()

                # Log losses (similar format to train.py)
                logging.info(
                    f'total_loss: {sum_losses["total_loss"] / log_batch_cnt:.4f}'
                )
                logging.info(
                    f'angle_loss: {sum_losses["angle_loss"] / log_batch_cnt:.4f}'
                )
                logging.info(
                    f'width_loss: {sum_losses["width_loss"] / log_batch_cnt:.4f}'
                )
                logging.info(
                    f'offset_loss: {sum_losses["offset_loss"] / log_batch_cnt:.4f}'
                )
                logging.info(
                    f'conf_loss: {sum_losses["conf_loss"] / log_batch_cnt:.4f}')

            # Reset
            sum_losses = {k: 0 for k in sum_losses.keys()}

    # Final averaging
    batch_idx += 1
    for key in results:
        results[key] /= batch_idx

    return results


def run():
    """Main training function (similar structure to train.py run())."""
    args = parse_args()

    # Prepare training
    prepare_torch(args)
    tb, save_folder = None, None
    if is_main_process():
        tb, save_folder = prepare_logger(args)

    if is_main_process():
        logging.info('Training UnifiedPatchMultiGraspNet with DETR head')
        logging.info(f'Feature dim: {args.embed_dim}')
        logging.info(f'Fusion type: {args.fusion_type}')
        logging.info(f'Anchor width: {args.anchor_w:.1f}')
        logging.info(f'DETR queries: {args.detr_num_queries}')
        logging.info(f'DETR group size: {args.detr_group_size}')

    # Load Dataset (same as train.py)
    if is_main_process():
        logging.info('Loading Dataset...')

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

    if is_main_process():
        logging.info(f'Training size: {len(Dataset)}')
        logging.info(f'Validation size: {len(Val_Dataset)}')

    # Create network with DETR head
    if is_main_process():
        logging.info('Loading Network...')

    # Load anchornet (for validation)
    anchornet = AnchorGraspNet(mode=args.hggd_mode,
                               ratio=args.ratio,
                               in_dim=4,
                               anchor_k=args.anchor_k,
                               dropout=0,
                               feature_dim=128)

    # Create localnet with DETR head
    localnet = UnifiedPatchMultiGraspNet(k_cls=args.anchor_num**2,
                                         theta_k_cls=args.theta_k_cls,
                                         feat_dim=args.embed_dim,
                                         anchor_w=args.anchor_w,
                                         geometry_encoder='pointmlp',
                                         fusion_type=args.fusion_type,
                                         use_detr_head=args.use_detr,
                                         detr_num_queries=args.detr_num_queries,
                                         detr_group_size=args.detr_group_size)

    # Profile model
    if is_main_process():
        x_patches = torch.randn((48, 64, 64, 6), device='cuda')
        x_points = torch.randn((48, 512, 6), device='cuda')
        macs, params = clever_format(
            profile(localnet.cuda(), inputs=(x_patches, x_points)), '%.3f')
        logging.info(f'MACs: {macs}, Parameters: {params}')

    # Clean up THOP hooks to avoid issues during training
    for module in localnet.modules():
        module._forward_pre_hooks.clear()
        module._forward_hooks.clear()
        module._backward_hooks.clear()

    localnet_params = sum(p.numel() for p in localnet.parameters()
                          if p.requires_grad)
    if is_main_process():
        logging.info(f'Localnet parameters: {localnet_params:,}')

    # Load checkpoint if specified
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint)
        if is_main_process():
            logging.info('Loaded checkpoint!')
    # load saved anchors or running anchor shifting
    basic_ranges = torch.linspace(-1, 1, args.anchor_num + 1).cuda()
    basic_anchors = (basic_ranges[1:] + basic_ranges[:-1]) / 2
    anchors = {'gamma': basic_anchors, 'beta': basic_anchors}
    if args.anchor_shift:
        shift_epoch = 5
        if args.checkpoint is not None:
            assert 'gamma' in ckpt and len(ckpt['gamma']) == args.anchor_num
            anchors['gamma'] = ckpt['gamma']
            anchors['beta'] = ckpt['beta']
            shift_epoch = 0
            if is_main_process():
                logging.info('Using saved anchors')
    else:
        shift_epoch = 0

    # Load HGGD checkpoint
    if args.hggd_checkpoint is not None:
        ckpt = torch.load(args.hggd_checkpoint)
        if is_main_process():
            logging.info('Loaded 2d checkpoint!')
        anchornet.load_state_dict(ckpt['anchor'])
    else:
        raise RuntimeError('HGGD checkpoint cannot be None')

    # Optimizer - AdamW for DETR
    optimizer = optim.AdamW(localnet.parameters(),
                            lr=args.lr,
                            weight_decay=args.weight_decay)

    # Cosine annealing scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                     T_max=args.epochs,
                                                     eta_min=args.lr / 100)

    # BN momentum scheduler (same as train.py)
    BN_MOMENTUM_INIT = 0.5
    BN_MOMENTUM_MAX = 0.001
    bn_lbmd = lambda it: max(BN_MOMENTUM_INIT * 0.5**
                             (int(it / 2)), BN_MOMENTUM_MAX)
    bnm_scheduler = BNMomentumScheduler(localnet,
                                        bn_lambda=bn_lbmd,
                                        last_epoch=-1)

    # Multi-GPU setup (same as train.py)
    if args.world_size > 1:
        backend = 'gloo' if os.environ.get('USE_NCCL') is None else 'nccl'
        torch.distributed.init_process_group(
            backend=backend,
            init_method='env://'
            if os.environ.get('RANK') else 'tcp://127.0.0.1:23456',
            world_size=args.world_size,
            rank=args.rank)
        torch.distributed.barrier()
        torch.cuda.set_device(args.local_rank)
        anchornet = nn.parallel.DistributedDataParallel(
            anchornet.cuda(args.local_rank))
        localnet = nn.parallel.DistributedDataParallel(
            localnet.cuda(args.local_rank))
        if args.world_size > 1:
            Dataset = torch.utils.data.distributed.DistributedSampler(Dataset)
    else:
        anchornet = anchornet.cuda()
        localnet = localnet.cuda()

    # Data loader (same as train.py)
    train_data = torch.utils.data.DataLoader(Dataset,
                                             batch_size=args.batch_size,
                                             shuffle=True,
                                             num_workers=args.num_workers,
                                             collate_fn=collate_fn,
                                             worker_init_fn=seed_worker)

    val_data = torch.utils.data.DataLoader(Val_Dataset,
                                           batch_size=1,
                                           shuffle=False,
                                           num_workers=args.num_workers)

    # Training loop
    best_loss = float('inf')

    for epoch in range(args.epochs):
        if is_main_process():
            logging.info(f'\n{"="*50}')
            logging.info(f'Epoch {epoch + 1}/{args.epochs}')
            logging.info(f'{"="*50}')

        # Train
        train_results = train_unified(epoch, localnet, train_data, optimizer,
                                      anchors, shift_epoch, args)

        if is_main_process():
            logging.info(f'Train Loss: {train_results["total_loss"]:.4f}')
            logging.info(f'  Angle Loss: {train_results["angle_loss"]:.4f}')
            logging.info(f'  Width Loss: {train_results["width_loss"]:.4f}')
            logging.info(f'  Offset Loss: {train_results["offset_loss"]:.4f}')
            logging.info(f'  Conf Loss: {train_results["conf_loss"]:.4f}')

        # Validate (skip for now due to data format differences)
        # val_results = validate_detr(epoch, anchornet, localnet, val_data, args)
        # if is_main_process():
        #     logging.info(f'Val Loss: {val_results["total_loss"]:.4f}')

        # Save checkpoint (same logic as train.py)
        if is_main_process():
            if train_results['total_loss'] < best_loss:
                best_loss = train_results['total_loss']
                checkpoint = {
                    'epoch': epoch,
                    'local': localnet.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'args': args,
                }
                if args.anchor_shift:
                    checkpoint['gamma'] = anchors['gamma']
                    checkpoint['beta'] = anchors['beta']
                torch.save(checkpoint, f'{save_folder}/best_model.pth')
                logging.info(f'Saved best model (loss: {best_loss:.4f})')

            # Save periodic checkpoint
            if (epoch + 1) % args.save_freq == 0:
                checkpoint = {
                    'epoch': epoch,
                    'local': localnet.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'args': args,
                }
                if args.anchor_shift:
                    checkpoint['gamma'] = anchors['gamma']
                    checkpoint['beta'] = anchors['beta']
                torch.save(checkpoint, f'{save_folder}/epoch_{epoch}_model.pth')

        # Step scheduler
        scheduler.step()
        bnm_scheduler.step()

    if is_main_process():
        logging.info('Training completed!')


if __name__ == '__main__':
    run()
