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
from tqdm import tqdm

try:
    from thop import clever_format, profile
except ImportError:
    clever_format = None
    profile = None

from dataset.config import camera as default_camera
from dataset.evaluation import (anchor_output_process, calculate_6d_match,
                                collision_detect, detect_6d_grasp_detr,
                                detect_6d_grasp_multi, sample_2d_centers)
from dataset.graspnet_dataset import GraspnetPointDataset, PartGraspDataset
from dataset.pc_dataset_tools import (data_process, get_center_group_label,
                                      get_ori_grasp_label, process_local_data)
from dataset.utils import extract_local_patches, shift_anchors
from models.anchornet import AnchorGraspNet
from models.losses import compute_multicls_loss, compute_theta_width_loss
from models.unified_graspnet import UnifiedPatchMultiGraspNet
from models.utils import BNMomentumScheduler
from models.detr_head import DETRGraspLoss
from train_utils import (eval_scale, get_optimizer, is_main_process, parse_args,
                         log_match_result, prepare_logger, prepare_torch)

# Constants for validation
dis_criterion = 0.05
rot_criterion = 0.25
eps = 1e-6


def convert_grasp_labels_to_detr_targets(gg_labels,
                                         anchor_w=60.0,
                                         device='cuda'):
    """Convert local grasp labels to DETR target format.

    Local labels follow the contract from `get_center_group_label(...)`:
        [x, y, z, theta, gamma, beta, width_2d, score, width_6d]

    - Offsets are relative to the local center, in meters
    - Width supervision should match the MLP branch and use width_6d
    - Angles are supervised directly in radians
    """
    targets = []
    for gg in gg_labels:
        if len(gg) == 0:
            targets.append({
                'angles': torch.zeros(0, 1, device=device),
                'gammas': torch.zeros(0, 1, device=device),
                'betas': torch.zeros(0, 1, device=device),
                'widths': torch.zeros(0, 1, device=device),
                'offsets': torch.zeros(0, 3, device=device)
            })
            continue

        if not isinstance(gg, torch.Tensor):
            gg = torch.from_numpy(gg).to(device)
        else:
            gg = gg.to(device)

        widths_raw = torch.clamp(gg[:, 8:9], min=1e-6)
        widths_log = torch.log(widths_raw * 1000.0 / anchor_w)

        targets.append({
            'angles': gg[:, 3:4],
            'gammas': gg[:, 4:5],
            'betas': gg[:, 5:6],
            'widths': widths_log,
            'offsets': gg[:, :3]
        })

    return targets


def get_detr_num_candidates(model):
    """Infer DETR candidate count from the grasp head when available."""
    module = model.module if hasattr(model, 'module') else model
    grasp_head = getattr(module, 'grasp_head', None)
    return getattr(grasp_head, 'total_candidates', None)


def build_detr_criterion(model=None):
    """Create DETR loss with the actual candidate count when possible."""
    return DETRGraspLoss(num_candidates=get_detr_num_candidates(model))


def select_detr_topk_predictions(pred_dict, topk):
    """Select top-k DETR candidates for each local center by confidence."""
    confidences = pred_dict['confidences'].squeeze(-1)
    topk = min(max(int(topk), 1), confidences.size(1))
    scores, indices = torch.topk(confidences, topk, dim=1)

    gathered = {'confidences': scores.unsqueeze(-1)}
    for key, value in pred_dict.items():
        if key == 'confidences':
            continue
        gather_index = indices.unsqueeze(-1).expand(-1, -1, value.size(-1))
        gathered[key] = torch.gather(value, 1, gather_index)
    return gathered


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


def validate_unified(epoch, anchornet, localnet, val_data, anchors, args):
    """Validation function supporting both DETR and MLP heads.

    Full pipeline: anchornet 2D detection -> local patches -> localnet -> 6D evaluation
    """
    fixed_grid_size = args.grid_size
    fixed_center_num = 48

    # Check which head is being used
    use_detr = getattr(
        localnet.module if hasattr(localnet, 'module') else localnet,
        'use_detr_head', False)

    # network eval mode
    anchornet.eval()
    localnet.eval()
    val_data.dataset.eval()

    # Initialize results dict (common metrics for both heads)
    results = {
        'total_loss': 0,
        'loss': 0,
        'cover_cnt': 0,
        'label_cnt': 0,
    }

    # Head-specific loss tracking
    if use_detr:
        results.update({
            'angle_loss': 0,
            'gamma_loss': 0,
            'beta_loss': 0,
            'width_loss': 0,
            'offset_loss': 0,
            'conf_loss': 0,
        })
        criterion = build_detr_criterion(localnet)
    else:
        results.update({
            'multi_cls_loss': 0,
            'offset_loss': 0,
            'theta_loss': 0,
            'losses': {},
        })

    # Multi-scale evaluation metrics
    for scale_factor in eval_scale:
        thre_dis = dis_criterion * scale_factor
        thre_rot = rot_criterion * scale_factor
        results[f'grasp_{scale_factor}'] = np.zeros((2, ))
        results[f'trans_{thre_dis}'] = np.zeros((2, ))
        results[f'rot_{thre_rot}'] = np.zeros((2, ))

    valid_center_num, total_center_num = 0, 0
    batch_idx = -1

    with torch.no_grad():
        for batch_data in tqdm(val_data,
                               desc='valid',
                               ncols=80,
                               disable=not is_main_process()):
            batch_idx += 1

            # Unpack data (format from GraspnetPointDataset)
            anchor_data, rgbs, depths, grasppaths, gtdepths, fullpcs, cameras = batch_data
            camera = cameras[0]
            rgb = rgbs.cuda()
            depth = depths.cuda()
            gtdepth = gtdepths.cuda()

            # Get scene points
            points, _, _ = val_data.dataset.helper.to_scene_points(
                rgb, depth, include_rgb=False)
            gtpcs, _, _ = val_data.dataset.helper.to_scene_points(
                rgb, gtdepth, include_rgb=False)

            # Get xyz maps
            xyzs = val_data.dataset.helper.to_xyz_maps(
                depth, vanilla=args.use_vanilla_coord)
            gtxyzs = val_data.dataset.helper.to_xyz_maps(
                gtdepth, vanilla=args.use_vanilla_coord)

            # Prepare rgbd for local patch extraction (like train.py)
            if args.use_fullpc:
                rgbd = torch.cat([rgb.squeeze(), gtxyzs.squeeze()], 0).float()
            else:
                rgbd = torch.cat([rgb.squeeze(), xyzs.squeeze()], 0).float()

            # 2D prediction with anchornet (use anchor_data like train.py)
            from dataset.pc_dataset_tools import data_process
            x, _, _, _, _ = anchor_data
            x = x.cuda()
            pred_2d, _ = anchornet(x)

            # Get labels
            gg_ori_labels = get_ori_grasp_label(grasppaths)
            all_grasp_labels = [np.load(gp) for gp in grasppaths]

            loc_map, cls_mask, theta_offset, depth_offset, width_offset = \
                anchor_output_process(*pred_2d, sigma=args.sigma)

            # Detect 2D grasp centers
            rect_gg = sample_2d_centers(loc_map,
                                        grid_size=fixed_grid_size,
                                        center_num=fixed_center_num,
                                        grasp_nms=fixed_grid_size)

            if rect_gg.size == 0:
                continue

            # Segment local point clouds
            rect_ggs = [rect_gg]
            pc_group, valid_local_centers, _, _, _, _ = data_process(
                gtpcs.cuda() if args.use_fullpc else points,
                depth.cuda(),
                rect_ggs,
                args.center_num,
                args.group_num, (args.input_w, args.input_h),
                grasp_widths=np.full((len(rect_gg), ), 0.10),
                is_training=False)
            rect_gg = rect_ggs[0]

            if pc_group.shape[0] == 0:
                continue

            # Extract local patches
            centers_depth = valid_local_centers[
                0][:, 2] if args.adaptive_patch else None
            local_patches = extract_local_patches(
                rgbd,
                rect_gg.centers,
                args.patch_size,
                args.input_w,
                args.input_h,
                adaptive_patch=args.adaptive_patch,
                anchor_w=0.10,
                camera=camera,
                centers_depth=centers_depth,
                return_type='torch')

            # Normalize space
            if args.norm_space:
                mask = (local_patches[..., -1:] > 0)
                patch_centers = valid_local_centers[0][:, None, None].expand(
                    -1, args.patch_size, args.patch_size, -1)
                local_patches[..., 3:] -= mask * patch_centers
                if args.use_vanilla_coord:
                    local_patches[..., 3] /= args.anchor_w / 1e3
                else:
                    local_patches[..., 3:] /= args.anchor_w / 1e3

            # Prepare point cloud input (same logic as train.py)
            if args.use_patchpc:
                # Use patch as point cloud
                input_pcs = local_patches.view(len(local_patches), -1,
                                               6).contiguous()
            else:
                # Use segmented point clouds from data_process
                # pc_group is already set based on use_fullpc in data_process
                input_pcs = pc_group

            # Ensure input_pcs has 6 channels
            if input_pcs.shape[-1] != 6:
                if input_pcs.shape[-1] == 3:
                    input_pcs = torch.cat([input_pcs, input_pcs], dim=-1)
                elif input_pcs.shape[-1] < 6:
                    repeat_factor = 6 // input_pcs.shape[-1] + 1
                    input_pcs = input_pcs.repeat(1, 1, repeat_factor)[:, :, :6]

            # Forward pass
            predictions = localnet(local_patches, input_pcs)

            # Get grasp labels for centers
            gg_labels, _ = get_center_group_label(valid_local_centers,
                                                  all_grasp_labels,
                                                  args.local_grasp_num,
                                                  dis=args.alpha)
            total_center_num += len(gg_labels)
            for gg in gg_labels:
                valid_center_num += len(gg) > 0

            if use_detr:
                # DETR head: compute DETR loss
                pred_dict = {
                    k: v
                    for k, v in predictions.items() if k in [
                        'angles', 'gammas', 'betas', 'widths', 'offsets',
                        'confidences'
                    ]
                }
                loss_dict = criterion(
                    pred_dict,
                    convert_grasp_labels_to_detr_targets(gg_labels,
                                                         anchor_w=args.anchor_w,
                                                         device='cuda'))

                for key in [
                        'total_loss', 'angle_loss', 'gamma_loss', 'beta_loss',
                        'width_loss', 'offset_loss', 'conf_loss'
                ]:
                    if key in loss_dict:
                        results[key] += loss_dict[key].item()

                selected_preds = select_detr_topk_predictions(
                    pred_dict, args.local_k)
                pred_grasp, pred_6d_gg = detect_6d_grasp_detr(
                    selected_preds['angles'],
                    selected_preds['gammas'],
                    selected_preds['betas'],
                    selected_preds['widths'],
                    selected_preds['offsets'],
                    selected_preds['confidences'],
                    valid_local_centers,
                    anchor_w=args.anchor_w,
                    alpha=args.alpha)

                if len(pred_grasp) > 0:
                    pred_grasp = torch.from_numpy(pred_grasp).to(
                        device='cuda', dtype=torch.float32)

                    points_sq = points.squeeze()
                    if args.collision_detect:
                        pred_gg, valid_mask = collision_detect(points_sq,
                                                               pred_6d_gg,
                                                               mode='graspnet')
                        pred_grasp = pred_grasp[valid_mask]
                    else:
                        pred_gg = pred_6d_gg

                    _, gt_valid_mask = collision_detect(
                        fullpcs.cuda().squeeze(), pred_gg, mode='graspnet')
                    pred_grasp_no_colli = pred_grasp[gt_valid_mask]

                    for scale_factor in eval_scale:
                        thre_dis = dis_criterion * scale_factor
                        thre_rot = rot_criterion * scale_factor
                        r_g, r_d, r_r = calculate_6d_match(
                            pred_grasp,
                            gg_ori_labels,
                            threshold_dis=thre_dis,
                            threshold_rot=thre_rot)
                        results[f'grasp_{scale_factor}'] += r_g
                        results[f'trans_{thre_dis}'] += r_d
                        results[f'rot_{thre_rot}'] += r_r

                    from dataset.evaluation import calculate_coverage
                    cover_cnt = calculate_coverage(pred_grasp_no_colli,
                                                   gg_ori_labels)
                    results['cover_cnt'] += cover_cnt
                    results['label_cnt'] += len(gg_ori_labels)
                    results['loss'] += loss_dict['total_loss'].item()
                else:
                    logging.warning('No DETR grasps detected after 6D decoding')
            else:
                # MLP head: compute anchor-based losses
                # Extract predictions from model output (dict format)
                # UnifiedPatchMultiGraspNet always expects (patches, points)
                predictions = localnet(local_patches, input_pcs)

                # Extract MLP head outputs from dict
                theta_cls = predictions['theta_cls']
                theta_offset = predictions['theta_offset']
                width_reg = predictions['width_reg']
                pred = predictions['anchor_cls']
                offset = predictions['offset_reg']

                # Compute theta loss
                theta_lossd = compute_theta_width_loss(theta_cls,
                                                       theta_offset,
                                                       width_reg,
                                                       gg_labels,
                                                       anchor_w=args.anchor_w)
                theta_loss = theta_lossd['loss']
                theta_losses = theta_lossd['losses']

                # Postprocess for 6D grasp detection
                theta_cls_np = theta_cls.sigmoid().clip(
                    eps, 1 - eps).detach().cpu().numpy()
                theta_offset_np = theta_offset.clip(-0.5,
                                                    0.5).detach().cpu().numpy()
                width_reg_np = width_reg.detach().cpu().numpy()

                from dataset.evaluation import get_thetas_widths
                thetas, widths_6d = get_thetas_widths(theta_cls_np,
                                                      theta_offset_np,
                                                      width_reg_np,
                                                      anchor_w=args.anchor_w,
                                                      rotation_num=1)
                thetas = thetas.squeeze()
                widths_6d = widths_6d.squeeze()
                grasp_info = torch.from_numpy(thetas)[:, None].cuda()

                # Get 6D grasp
                rect_gg.thetas = thetas
                pred_grasp, pred_6d_gg = detect_6d_grasp_multi(
                    camera,
                    thetas,
                    widths_6d,
                    pred,
                    offset,
                    valid_local_centers,
                    anchors,
                    alpha=args.alpha,
                    k=args.local_k)
                pred_grasp = torch.from_numpy(pred_grasp).to(
                    device='cuda', dtype=torch.float32)

                # Compute classification losses
                multi_cls_loss, offset_loss = compute_multicls_loss(pred,
                                                                    offset,
                                                                    gg_labels,
                                                                    grasp_info,
                                                                    anchors,
                                                                    args=args)

                # Collision detection
                points_sq = points.squeeze()
                if args.collision_detect:
                    pred_gg, valid_mask = collision_detect(points_sq,
                                                           pred_6d_gg,
                                                           mode='graspnet')
                    pred_grasp = pred_grasp[valid_mask]
                else:
                    pred_gg = pred_6d_gg

                _, gt_valid_mask = collision_detect(fullpcs.cuda().squeeze(),
                                                    pred_gg,
                                                    mode='graspnet')
                pred_grasp_no_colli = pred_grasp[gt_valid_mask]

                # Multi-scale evaluation
                for scale_factor in eval_scale:
                    thre_dis = dis_criterion * scale_factor
                    thre_rot = rot_criterion * scale_factor
                    r_g, r_d, r_r = calculate_6d_match(pred_grasp,
                                                       gg_ori_labels,
                                                       threshold_dis=thre_dis,
                                                       threshold_rot=thre_rot)
                    results[f'grasp_{scale_factor}'] += r_g
                    results[f'trans_{thre_dis}'] += r_d
                    results[f'rot_{thre_rot}'] += r_r

                # Coverage
                from dataset.evaluation import calculate_coverage
                cover_cnt = calculate_coverage(pred_grasp_no_colli,
                                               gg_ori_labels)
                results['cover_cnt'] += cover_cnt
                results['label_cnt'] += len(gg_ori_labels)

                # Loss accumulation
                loss = theta_loss + multi_cls_loss + offset_loss
                results['loss'] += loss.item()
                results['total_loss'] += loss.item()
                results['theta_loss'] += theta_loss.item()
                results['multi_cls_loss'] += multi_cls_loss.item()
                results['offset_loss'] += offset_loss.item()
                for ln, l in theta_losses.items():
                    if ln not in results['losses']:
                        results['losses'][ln] = 0
                    results['losses'][ln] += l.item()

    # Final statistics
    if total_center_num > 0:
        logging.info(
            f'valid center == {valid_center_num / total_center_num:.2f}')

    # Average results
    for key in list(results.keys()):
        if isinstance(results[key],
                      (int, float)) and key not in ['cover_cnt', 'label_cnt']:
            results[key] /= max(batch_idx, 1)

    return results


def train_unified(epoch, localnet, train_data, optimizer, anchors, shift_epoch,
                  args):
    """Train one epoch with DETR or MLP loss (similar structure to train.py
    train)."""
    localnet.train()

    # Check which head is being used
    use_detr = getattr(
        localnet.module if hasattr(localnet, 'module') else localnet,
        'use_detr_head', False)

    # Initialize results dict based on head type
    if use_detr:
        results = {
            'total_loss': 0,
            'angle_loss': 0,
            'gamma_loss': 0,
            'beta_loss': 0,
            'width_loss': 0,
            'offset_loss': 0,
            'conf_loss': 0,
        }
    else:
        results = {
            'total_loss': 0,
            'theta_loss': 0,
            'multi_cls_loss': 0,
            'offset_loss': 0,
            'losses': {},
        }

    sum_losses = {k: 0 for k in results.keys() if k != 'losses'}
    batch_idx = -1
    start = time()

    # Timing statistics (only if --timing is enabled)
    if args.timing:
        time_data = 0
        time_preprocess = 0
        time_forward = 0
        time_loss = 0
        time_backward = 0
        time_anchor_shift = 0

    optimizer.zero_grad()

    # Initialize loss function (only for DETR head)
    criterion = build_detr_criterion(localnet)

    # For anchor shift (only used with MLP head)
    cur_labels = torch.zeros((0, 9), dtype=torch.float32, device='cuda')

    for idxs, _, _, _, data_list, camera_list in tqdm(train_data,
                                                      desc='train',
                                                      ncols=80):
        batch_idx += 1

        # Process local data (same as train.py)
        if args.timing:
            t0 = time()
        local_centers, local_patches, local_partialpcs, local_gtpcs, gg_labels, total_labels = process_local_data(
            data_list,
            args.group_num,
            args.center_num,
            mode='fps',
            aug_theta=args.aug_theta,
            aug_scale=args.aug_scale)
        if args.timing:
            time_data += time() - t0

        # Prepare patches
        if args.timing:
            t0 = time()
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
        if args.timing:
            time_preprocess += time() - t0

        # Forward pass
        if args.timing:
            t0 = time()
        predictions = localnet(local_patches, input_pcs)
        if args.timing:
            time_forward += time() - t0

        t0 = time()
        if use_detr:
            # DETR head: compute DETR loss
            pred_dict = {
                k: v
                for k, v in predictions.items() if k in [
                    'angles', 'gammas', 'betas', 'widths', 'offsets',
                    'confidences'
                ]
            }
            loss_dict = criterion(
                pred_dict,
                convert_grasp_labels_to_detr_targets(gg_labels,
                                                     anchor_w=args.anchor_w,
                                                     device='cuda'))
            loss = loss_dict['total_loss']
        else:
            # MLP head: compute anchor-based losses
            # predictions is a dict with keys: theta_cls, theta_offset, width_reg, anchor_cls, offset_reg
            theta_cls = predictions['theta_cls']
            theta_offset = predictions['theta_offset']
            width_reg = predictions['width_reg']
            pred = predictions['anchor_cls']
            offset = predictions['offset_reg']
            theta_lossd = compute_theta_width_loss(theta_cls,
                                                   theta_offset,
                                                   width_reg,
                                                   gg_labels,
                                                   anchor_w=args.anchor_w)
            theta_loss = theta_lossd['loss']
            theta_losses = theta_lossd['losses']

            # Get grasp_info from theta predictions (same as train.py)
            # Detach to avoid gradient issues in compute_multicls_loss
            eps = 1e-6
            theta_cls_sigmoid = theta_cls.sigmoid().clip(eps, 1 - eps).detach()
            anchors_idx = theta_cls_sigmoid.max(1)[1].unsqueeze(1)
            theta_range = torch.pi
            anchor_step = theta_range / theta_cls.shape[1]
            da = torch.gather(theta_offset.clip(-0.5, 0.5).detach(),
                              dim=1,
                              index=anchors_idx)
            thetas = anchor_step * (anchors_idx + da + 0.5) - theta_range / 2
            grasp_info = thetas

            multi_cls_loss, offset_loss = compute_multicls_loss(pred,
                                                                offset,
                                                                gg_labels,
                                                                grasp_info,
                                                                anchors,
                                                                args=args)

            loss = theta_loss + multi_cls_loss + offset_loss
            loss_dict = {
                'total_loss': loss,
                'theta_loss': theta_loss,
                'multi_cls_loss': multi_cls_loss,
                'offset_loss': offset_loss,
                'losses': theta_losses
            }
        if args.timing:
            time_loss += time() - t0

        # Backward
        if args.timing:
            t0 = time()
        loss.backward()

        # Gradient clipping (important for DETR/Transformer)
        if batch_idx > 0 and batch_idx % args.step_cnt == 0:
            nn.utils.clip_grad_norm_(localnet.parameters(), max_norm=5.0)
            optimizer.step()
            optimizer.zero_grad()
        if args.timing:
            time_backward += time() - t0

        # Collect labels for anchor shift (only for MLP head)
        if not use_detr and epoch < shift_epoch:
            t0 = time()
            cur_labels = torch.cat([cur_labels, total_labels], 0)
            if len(cur_labels) > 1e7:
                old_gammas = anchors['gamma'].clone()
                old_betas = anchors['beta'].clone()
                anchors = shift_anchors(cur_labels.cpu(), anchors)
                error = (old_gammas - anchors['gamma']).abs().sum()
                error += (old_betas - anchors['beta']).abs().sum()
                if is_main_process():
                    logging.info(f'shift error == {error:.5f}')
            if args.timing:
                time_anchor_shift += time() - t0

        # Accumulate losses
        for key in results:
            if key in loss_dict and key != 'losses':
                sum_losses[key] += loss_dict[key].item()
                results[key] += loss_dict[key].item()

        # Logging (aligned with train.py format)
        log_batch_cnt = max(1, 200 // args.batch_size)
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
                if use_detr:
                    logging.info(
                        f'angle_loss: {sum_losses["angle_loss"] / log_batch_cnt:.4f}'
                    )
                    logging.info(
                        f'gamma_loss: {sum_losses["gamma_loss"] / log_batch_cnt:.4f}'
                    )
                    logging.info(
                        f'beta_loss: {sum_losses["beta_loss"] / log_batch_cnt:.4f}'
                    )
                    logging.info(
                        f'width_loss: {sum_losses["width_loss"] / log_batch_cnt:.4f}'
                    )
                    logging.info(
                        f'offset_loss: {sum_losses["offset_loss"] / log_batch_cnt:.4f}'
                    )
                    logging.info(
                        f'conf_loss: {sum_losses["conf_loss"] / log_batch_cnt:.4f}'
                    )
                else:
                    logging.info(
                        f'theta_loss: {sum_losses["theta_loss"] / log_batch_cnt:.4f}'
                    )
                    logging.info(
                        f'multi_cls_loss: {sum_losses["multi_cls_loss"] / log_batch_cnt:.4f}'
                    )
                    logging.info(
                        f'offset_loss: {sum_losses["offset_loss"] / log_batch_cnt:.4f}'
                    )

            # Reset
            sum_losses = {k: 0 for k in sum_losses.keys()}

            # Log timing breakdown
            if args.timing and is_main_process():
                total_time = time_data + time_preprocess + time_forward + time_loss + time_backward + time_anchor_shift
                if total_time > 0:
                    logging.info(
                        f'Timing (avg per batch, {log_batch_cnt} batches):')
                    logging.info(
                        f'  Data loading:   {time_data / log_batch_cnt:.3f}s ({time_data/total_time*100:.1f}%)'
                    )
                    logging.info(
                        f'  Preprocessing:  {time_preprocess / log_batch_cnt:.3f}s ({time_preprocess/total_time*100:.1f}%)'
                    )
                    logging.info(
                        f'  Forward:        {time_forward / log_batch_cnt:.3f}s ({time_forward/total_time*100:.1f}%)'
                    )
                    logging.info(
                        f'  Loss compute:   {time_loss / log_batch_cnt:.3f}s ({time_loss/total_time*100:.1f}%)'
                    )
                    logging.info(
                        f'  Backward:       {time_backward / log_batch_cnt:.3f}s ({time_backward/total_time*100:.1f}%)'
                    )
                    if time_anchor_shift > 0:
                        logging.info(
                            f'  Anchor shift:   {time_anchor_shift / log_batch_cnt:.3f}s ({time_anchor_shift/total_time*100:.1f}%)'
                        )
                    logging.info(
                        f'  Total:          {total_time / log_batch_cnt:.3f}s')

                # Reset timers
                time_data = 0
                time_preprocess = 0
                time_forward = 0
                time_loss = 0
                time_backward = 0
                time_anchor_shift = 0

    # Final averaging
    batch_idx += 1
    for key in results:
        if key != 'losses' and isinstance(results[key], (int, float)):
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
        head_type = 'DETR' if args.use_detr else 'MLP'
        logging.info(
            f'Training UnifiedPatchMultiGraspNet with {head_type} head')
        logging.info(f'Feature dim: {args.embed_dim}')
        logging.info(f'Fusion type: {args.fusion_type}')
        logging.info(f'Anchor width: {args.anchor_w:.1f}')
        if args.use_detr:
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
                                         geometry_encoder=args.mode,
                                         fusion_type=args.fusion_type,
                                         use_detr_head=args.use_detr,
                                         detr_num_queries=args.detr_num_queries,
                                         detr_group_size=args.detr_group_size)

    # Profile model when THOP is available
    if is_main_process():
        if profile is not None and clever_format is not None:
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
        else:
            logging.warning(
                'thop is not installed; skip MACs/parameters profiling.')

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

    # StepLR scheduler (same as train.py)
    step_size = max(args.epochs // 2, 1)  # Ensure step_size >= 1
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size, 0.1)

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

    # Check which head is being used (for logging)
    use_detr = getattr(
        localnet.module if hasattr(localnet, 'module') else localnet,
        'use_detr_head', False)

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
        scheduler.step()
        bnm_scheduler.step()

        # Log training losses to tensorboard (same as train.py)
        if is_main_process():
            tb.add_scalar('train_loss/loss', train_results['total_loss'], epoch)
            logging.info(f'Train Loss: {train_results["total_loss"]:.4f}')
            if use_detr:
                tb.add_scalar('train_loss/angle_loss',
                              train_results['angle_loss'], epoch)
                tb.add_scalar('train_loss/gamma_loss',
                              train_results['gamma_loss'], epoch)
                tb.add_scalar('train_loss/beta_loss',
                              train_results['beta_loss'], epoch)
                tb.add_scalar('train_loss/width_loss',
                              train_results['width_loss'], epoch)
                tb.add_scalar('train_loss/offset_loss',
                              train_results['offset_loss'], epoch)
                tb.add_scalar('train_loss/conf_loss',
                              train_results['conf_loss'], epoch)
                logging.info(f'  Angle Loss: {train_results["angle_loss"]:.4f}')
                logging.info(f'  Gamma Loss: {train_results["gamma_loss"]:.4f}')
                logging.info(f'  Beta Loss: {train_results["beta_loss"]:.4f}')
                logging.info(f'  Width Loss: {train_results["width_loss"]:.4f}')
                logging.info(
                    f'  Offset Loss: {train_results["offset_loss"]:.4f}')
                logging.info(f'  Conf Loss: {train_results["conf_loss"]:.4f}')
            else:
                tb.add_scalar('train_loss/theta_loss',
                              train_results['theta_loss'], epoch)
                tb.add_scalar('train_loss/multi_cls_loss',
                              train_results['multi_cls_loss'], epoch)
                tb.add_scalar('train_loss/offset_loss',
                              train_results['offset_loss'], epoch)
                logging.info(f'  Theta Loss: {train_results["theta_loss"]:.4f}')
                logging.info(
                    f'  MultiCls Loss: {train_results["multi_cls_loss"]:.4f}')
                logging.info(
                    f'  Offset Loss: {train_results["offset_loss"]:.4f}')

        # Validate
        logging.info('Validating...')
        val_results = validate_unified(epoch, anchornet, localnet, val_data,
                                       anchors, args)

        # Log validation results and save checkpoint (same as train.py)
        if is_main_process():
            # Log validation losses to tensorboard
            tb.add_scalar('val_loss/loss', val_results['loss'], epoch)
            # Coverage
            if val_results['label_cnt'] > 0:
                coverage = val_results['cover_cnt'] / val_results['label_cnt']
                tb.add_scalar('coverage', coverage, epoch)
                logging.info(
                    f'Val Coverage: {coverage:.2f} ({val_results["cover_cnt"]:.0f}/{val_results["label_cnt"]:.0f})'
                )
            # Multi-scale accuracy metrics (same format as train.py)
            log_match_result(val_results, dis_criterion, rot_criterion)

            # Save checkpoint (same format as train.py)
            t_grasp, f_grasp = val_results['grasp_0.2']
            acc = t_grasp / (t_grasp + f_grasp) if (t_grasp +
                                                    f_grasp) > 0 else 0
            tb.add_scalar('score', acc, epoch)
            cover_cnt = val_results['cover_cnt']
            label_cnt = val_results['label_cnt']
            cover_rate = cover_cnt / label_cnt if label_cnt > 0 else 0
            torch.save(
                {
                    'anchor':
                    anchornet.module.state_dict() if hasattr(
                        anchornet, 'module') else anchornet.state_dict(),
                    'local':
                    localnet.module.state_dict()
                    if hasattr(localnet, 'module') else localnet.state_dict(),
                    'optimizer':
                    optimizer.state_dict(),
                    'gamma':
                    anchors['gamma'],
                    'beta':
                    anchors['beta']
                },
                os.path.join(
                    save_folder,
                    f'epoch_{epoch}_acc_{acc:.3f}_cover_{cover_rate:.3f}.pth'))

    if is_main_process():
        logging.info('Training completed!')

    # multi gpu
    if args.world_size > 1:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    run()
