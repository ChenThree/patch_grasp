"""Training script for UnifiedPatchMultiGraspNet.

Supports both DETR-style and Anchor-based (MLP) grasp prediction heads. This script integrates the unified architecture
with the existing training pipeline.
"""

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

from dataset.evaluation import (anchor_output_process, calculate_6d_match,
                                collision_detect, detect_6d_grasp_detr,
                                detect_6d_grasp_multi, sample_2d_centers)
from dataset.graspnet_dataset import GraspnetPointDataset, PartGraspDataset
from dataset.pc_dataset_tools import (get_center_group_label,
                                      get_ori_grasp_label, process_local_data)
from dataset.utils import extract_local_patches, shift_anchors
from models.anchornet import AnchorGraspNet
from models.losses import compute_multicls_loss, compute_theta_width_loss
from models.unified_graspnet import UnifiedPatchMultiGraspNet
from models.utils import BNMomentumScheduler
from models.detr_head import DETRGraspLoss
from train_utils import (
    CAMERA_NAMES, build_domain_labels, build_local_patch_aug_config,
    compute_camera_hggd_params, eval_scale, flatten_domain_logits,
    get_coverage_rate, get_graspnet_score, get_grl_alpha, get_optimizer,
    get_training_progress, is_main_process, log_match_result, parse_args,
    prepare_logger, prepare_torch, resolve_camera_path,
    summarize_camera_metrics, update_model_grl_alpha)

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


def get_accumulation_steps(step_cnt):
    """Normalize gradient accumulation steps to a valid positive integer."""
    return max(int(step_cnt), 1)


def get_accumulation_divisor(batch_idx, total_batches, accumulation_steps):
    """Use a smaller divisor for the last incomplete accumulation window."""
    remainder = total_batches % accumulation_steps
    if remainder > 0 and batch_idx >= total_batches - remainder:
        return remainder
    return accumulation_steps


def should_step_optimizer(batch_idx, total_batches, accumulation_steps):
    """Step on each full accumulation window and flush the tail window."""
    cur_batch = batch_idx + 1
    return (cur_batch % accumulation_steps == 0 or cur_batch == total_batches)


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


def validate_unified(epoch,
                     anchornet,
                     localnet,
                     val_data,
                     anchors,
                     args,
                     eval_name=None,
                     eval_grid_size=None):
    """Validation function supporting both DETR and MLP heads.

    Full pipeline: anchornet 2D detection -> local patches -> localnet -> 6D evaluation
    """
    fixed_grid_size = args.grid_size if eval_grid_size is None else eval_grid_size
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
    evaluated_batches = 0

    with torch.no_grad():
        for batch_data in tqdm(
                val_data,
                desc=f'valid-{eval_name}' if eval_name else 'valid',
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
            evaluated_batches += 1

            if use_detr:
                # DETR head: compute DETR loss
                pred_dict = {
                    k: v
                    for k, v in predictions.items() if k in [
                        'angles', 'gammas', 'betas', 'widths', 'offsets',
                        'confidence_logits', 'confidences'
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
                results['loss'] += loss_dict['total_loss'].item()
                results['label_cnt'] += len(gg_ori_labels)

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
                else:
                    logging.warning('No DETR grasps detected after 6D decoding')
            else:
                # MLP head: compute anchor-based losses from the forward pass
                # already computed above.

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

    # Average scalar losses over batches that produced valid local inputs.
    if evaluated_batches > 0:
        for key in list(results.keys()):
            if isinstance(
                    results[key],
                (int, float)) and key not in ['cover_cnt', 'label_cnt']:
                results[key] /= evaluated_batches

    return results


def train_unified(epoch,
                  localnet,
                  train_data,
                  optimizer,
                  anchors,
                  shift_epoch,
                  args,
                  sensor_aug_cfg=None):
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
            'domain_loss': 0,
        }
    else:
        results = {
            'total_loss': 0,
            'theta_loss': 0,
            'multi_cls_loss': 0,
            'offset_loss': 0,
            'domain_loss': 0,
            'losses': {},
        }

    sum_losses = {k: 0 for k in results.keys() if k != 'losses'}
    batch_idx = -1
    start = time()
    total_batches = len(train_data)
    accumulation_steps = get_accumulation_steps(args.step_cnt)

    # Timing statistics (only if --timing is enabled)
    if args.timing:
        time_data = 0
        time_preprocess = 0
        time_forward = 0
        time_loss = 0
        time_backward = 0
        time_anchor_shift = 0

    optimizer.zero_grad()

    # Initialize loss function only for the DETR head.
    criterion = build_detr_criterion(localnet) if use_detr else None

    # For anchor shift (only used with MLP head)
    cur_labels = torch.zeros((0, 9), dtype=torch.float32, device='cuda')

    for idxs, _, _, _, data_list, camera_list in tqdm(
            train_data, desc='train', ncols=80, disable=not is_main_process()):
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
            aug_scale=args.aug_scale,
            sensor_aug_cfg=sensor_aug_cfg)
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

        if args.use_grl:
            progress = get_training_progress(epoch, batch_idx, total_batches,
                                             args.epochs)
            current_grl_alpha = get_grl_alpha(args, progress)
            update_model_grl_alpha(localnet, current_grl_alpha)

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
                    'confidence_logits', 'confidences'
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

        grl_loss = torch.zeros((), device=loss.device)
        if args.use_grl:
            flat_source_cls = flatten_domain_logits(predictions['source_cls'])
            source_label = build_domain_labels(camera_list,
                                               flat_source_cls.shape[0],
                                               flat_source_cls.device)
            grl_loss = F.cross_entropy(flat_source_cls, source_label)
            loss = loss + args.grl_loss_weight * grl_loss
            loss_dict['domain_loss'] = grl_loss
            loss_dict['total_loss'] = loss

        if args.timing:
            time_loss += time() - t0

        # Backward with tail-aware gradient accumulation.
        if args.timing:
            t0 = time()
        accumulation_divisor = get_accumulation_divisor(batch_idx,
                                                        total_batches,
                                                        accumulation_steps)
        (loss / accumulation_divisor).backward()

        # Gradient clipping (important for DETR/Transformer).
        if should_step_optimizer(batch_idx, total_batches, accumulation_steps):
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
                if args.use_grl:
                    logging.info(
                        f'domain_loss: {sum_losses["domain_loss"] / log_batch_cnt:.4f}'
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
    num_batches = batch_idx + 1
    if num_batches > 0:
        for key in results:
            if key != 'losses' and isinstance(results[key], (int, float)):
                results[key] /= num_batches

    return results


def get_eval_camera_names(args):
    return list(CAMERA_NAMES) if args.camera == 'mix' else [args.camera]


def build_validation_dataset(args, camera_name, scene_ids):
    dataset_path = resolve_camera_path(args.dataset_path, camera_name)
    gtdepth_path = resolve_camera_path(args.gtdepth_path, camera_name)
    local_data_path = resolve_camera_path(args.local_data_path, camera_name)
    anchor_w_hggd, grid_size, min_dis = compute_camera_hggd_params(
        camera_name, args.input_w, args.anchor_w_hggd_m, args.grid_size_m,
        args.min_dis_m)
    dataset = GraspnetPointDataset(args.all_points_num,
                                   camera_name,
                                   dataset_path,
                                   args.scene_path,
                                   args.fullpc_path,
                                   gtdepth_path,
                                   local_data_path,
                                   scene_ids,
                                   noise=args.noise,
                                   sigma=args.sigma,
                                   min_dis=min_dis,
                                   ratio=args.ratio,
                                   anchor_k=args.anchor_k,
                                   anchor_z=args.anchor_z,
                                   anchor_w=anchor_w_hggd,
                                   grasp_count=args.grasp_count,
                                   output_size=(args.input_w, args.input_h),
                                   random_rotate=False,
                                   random_zoom=False,
                                   view_num=5)
    return dataset, grid_size


def build_anchor_network(args, camera_name):
    checkpoint_path = resolve_camera_path(args.hggd_checkpoint,
                                          camera_name,
                                          check_exists=True)
    if not os.path.exists(checkpoint_path):
        checkpoint_path = args.hggd_checkpoint
        if is_main_process():
            logging.warning(
                f'Camera-specific HGGD checkpoint for {camera_name} not found. '
                f'Fallback to {checkpoint_path}.')

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    anchor_model = AnchorGraspNet(mode=args.hggd_mode,
                                  ratio=args.ratio,
                                  in_dim=4,
                                  anchor_k=args.anchor_k,
                                  dropout=0,
                                  feature_dim=128)
    anchor_model.load_state_dict(checkpoint['anchor'])
    return anchor_model, checkpoint_path


def module_state_dict(model):
    return model.module.state_dict() if hasattr(
        model, 'module') else model.state_dict()


def build_checkpoint_payload(anchor_nets, localnet, optimizer, anchors, epoch,
                             summary, hggd_checkpoint_paths):
    primary_camera = summary['ordered_cameras'][0]
    return {
        'epoch': epoch,
        'primary_camera': primary_camera,
        'anchor': module_state_dict(anchor_nets[primary_camera]),
        'anchor_by_camera': {
            camera_name: module_state_dict(anchor_model)
            for camera_name, anchor_model in anchor_nets.items()
        },
        'local': module_state_dict(localnet),
        'optimizer': optimizer.state_dict(),
        'gamma': anchors['gamma'],
        'beta': anchors['beta'],
        'camera_metrics': summary['per_camera'],
        'selection_metric': summary['selection_metric'],
        'selection_score': summary['selection_score'],
        'worst_score': summary['worst_score'],
        'mean_score': summary['mean_score'],
        'score_gap': summary['score_gap'],
        'hggd_checkpoint_paths': hggd_checkpoint_paths,
    }


def log_camera_validation(tb, camera_name, results, epoch, use_detr):
    tb.add_scalar(f'val/{camera_name}/loss', results['loss'], epoch)
    tb.add_scalar(f'val/{camera_name}/score', get_graspnet_score(results),
                  epoch)
    tb.add_scalar(f'val/{camera_name}/coverage', get_coverage_rate(results),
                  epoch)
    if use_detr:
        for key in [
                'angle_loss', 'gamma_loss', 'beta_loss', 'width_loss',
                'offset_loss', 'conf_loss'
        ]:
            tb.add_scalar(f'val/{camera_name}/{key}', results.get(key, 0.0),
                          epoch)
    else:
        tb.add_scalar(f'val/{camera_name}/theta_loss',
                      results.get('theta_loss', 0.0), epoch)
        tb.add_scalar(f'val/{camera_name}/multi_cls_loss',
                      results.get('multi_cls_loss', 0.0), epoch)
        tb.add_scalar(f'val/{camera_name}/offset_loss',
                      results.get('offset_loss', 0.0), epoch)


def run():
    """Main training function (similar structure to train.py run())."""
    args = parse_args()
    args.step_cnt = get_accumulation_steps(args.step_cnt)
    sensor_aug_cfg = build_local_patch_aug_config(args)

    # Prepare training
    prepare_torch(args)
    tb, save_folder = prepare_logger(args)

    eval_cameras = get_eval_camera_names(args)
    save_freq = max(int(args.save_freq), 1)

    if is_main_process():
        head_type = 'DETR' if args.use_detr else 'MLP'
        logging.info(
            f'Training UnifiedPatchMultiGraspNet with {head_type} head')
        logging.info(f'Feature dim: {args.embed_dim}')
        logging.info(f'Fusion type: {args.fusion_type}')
        logging.info(f'Anchor width: {args.anchor_w:.1f}')
        logging.info(f'Validation cameras: {eval_cameras}')
        logging.info(
            f'Validation selection metric: {args.val_selection_metric}')
        if args.val_selection_metric == 'penalized_mean':
            logging.info(f'Validation gap weight: {args.val_gap_weight:.3f}')
        if args.use_grl and args.camera != 'mix':
            logging.warning('GRL is enabled, but training camera is not mix. '
                            'Domain supervision may degenerate to a single '
                            'camera class.')
        if sensor_aug_cfg['enabled']:
            logging.info(f'Patch sensor augmentation: {sensor_aug_cfg}')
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
    val_datasets = {}
    val_grid_sizes = {}
    for camera_name in eval_cameras:
        dataset, grid_size = build_validation_dataset(args, camera_name,
                                                      val_list)
        val_datasets[camera_name] = dataset
        val_grid_sizes[camera_name] = grid_size

    if is_main_process():
        logging.info(f'Training size: {len(Dataset)}')
        for camera_name, dataset in val_datasets.items():
            logging.info(
                f'Validation size ({camera_name}): {len(dataset)}  grid={val_grid_sizes[camera_name]}'
            )

    # Create network with DETR head
    if is_main_process():
        logging.info('Loading Network...')

    localnet = UnifiedPatchMultiGraspNet(k_cls=args.anchor_num**2,
                                         theta_k_cls=args.theta_k_cls,
                                         feat_dim=args.embed_dim,
                                         anchor_w=args.anchor_w,
                                         geometry_encoder=args.mode,
                                         fusion_type=args.fusion_type,
                                         use_info=args.use_info,
                                         use_grl=args.use_grl,
                                         grl_alpha=args.grl_alpha,
                                         use_detr_head=args.use_detr,
                                         detr_num_queries=args.detr_num_queries,
                                         detr_group_size=args.detr_group_size)

    if is_main_process():
        if profile is not None and clever_format is not None:
            x_patches = torch.randn((48, 64, 64, 6), device='cuda')
            x_points = torch.randn((48, 512, 6), device='cuda')
            macs, params = clever_format(
                profile(localnet.cuda(), inputs=(x_patches, x_points)), '%.3f')
            logging.info(f'MACs: {macs}, Parameters: {params}')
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

    checkpoint_path = args.resume if args.resume is not None else args.checkpoint
    training_ckpt = None
    start_epoch = 0
    best_selection_score = -float('inf')
    if checkpoint_path is not None:
        training_ckpt = torch.load(checkpoint_path, map_location='cpu')
        if 'local' in training_ckpt:
            load_msg = localnet.load_state_dict(training_ckpt['local'],
                                                strict=False)
            if is_main_process():
                logging.info(f'Loaded local checkpoint from {checkpoint_path}')
                if load_msg.missing_keys:
                    logging.info(f'Missing local keys: {load_msg.missing_keys}')
                if load_msg.unexpected_keys:
                    logging.info(
                        f'Unexpected local keys: {load_msg.unexpected_keys}')
        elif is_main_process():
            logging.warning(
                f'Checkpoint {checkpoint_path} does not contain local weights.')

        if args.resume is not None:
            start_epoch = int(training_ckpt.get('epoch', -1)) + 1
            best_selection_score = float(
                training_ckpt.get(
                    'best_selection_score',
                    training_ckpt.get('selection_score', -float('inf'))))
            if is_main_process():
                logging.info(f'Resuming training from epoch {start_epoch}')

    basic_ranges = torch.linspace(-1, 1, args.anchor_num + 1).cuda()
    basic_anchors = (basic_ranges[1:] + basic_ranges[:-1]) / 2
    anchors = {'gamma': basic_anchors, 'beta': basic_anchors}
    if args.anchor_shift:
        shift_epoch = 5
        if training_ckpt is not None and 'gamma' in training_ckpt:
            anchors['gamma'] = training_ckpt['gamma']
            anchors['beta'] = training_ckpt['beta']
            shift_epoch = 0
            if is_main_process():
                logging.info('Using saved anchors')
    else:
        shift_epoch = 0

    if args.hggd_checkpoint is None:
        raise RuntimeError('HGGD checkpoint cannot be None')

    anchor_nets = {}
    hggd_checkpoint_paths = {}
    for camera_name in eval_cameras:
        anchor_model, checkpoint_used = build_anchor_network(args, camera_name)
        anchor_nets[camera_name] = anchor_model
        hggd_checkpoint_paths[camera_name] = checkpoint_used
        if is_main_process():
            logging.info(
                f'Loaded 2D checkpoint for {camera_name}: {checkpoint_used}')

    optimizer = get_optimizer(args, localnet.parameters())
    if args.resume is not None and training_ckpt is not None and 'optimizer' in training_ckpt:
        optimizer.load_state_dict(training_ckpt['optimizer'])
        if is_main_process():
            logging.info('Loaded optimizer state from resume checkpoint')

    step_size = max(args.epochs // 2, 1)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size, 0.1)

    BN_MOMENTUM_INIT = 0.5
    BN_MOMENTUM_MAX = 0.001
    bn_lbmd = lambda it: max(BN_MOMENTUM_INIT * 0.5**
                             (int(it / 2)), BN_MOMENTUM_MAX)
    bnm_scheduler = BNMomentumScheduler(localnet,
                                        bn_lambda=bn_lbmd,
                                        last_epoch=-1)
    for _ in range(start_epoch):
        scheduler.step()
        bnm_scheduler.step()

    train_sampler = None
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
        localnet = nn.parallel.DistributedDataParallel(
            localnet.cuda(args.local_rank))
        anchor_nets = {
            camera_name: anchor_model.cuda(args.local_rank)
            for camera_name, anchor_model in anchor_nets.items()
        }
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            Dataset, shuffle=True)
    else:
        localnet = localnet.cuda()
        anchor_nets = {
            camera_name: anchor_model.cuda()
            for camera_name, anchor_model in anchor_nets.items()
        }

    g = torch.Generator()
    g.manual_seed(args.random_seed)
    train_data = torch.utils.data.DataLoader(Dataset,
                                             batch_size=args.batch_size,
                                             shuffle=(train_sampler is None),
                                             sampler=train_sampler,
                                             num_workers=args.num_workers,
                                             pin_memory=True,
                                             collate_fn=collate_fn,
                                             worker_init_fn=seed_worker,
                                             generator=g)

    val_loaders = {
        camera_name:
        torch.utils.data.DataLoader(val_datasets[camera_name],
                                    batch_size=1,
                                    shuffle=False,
                                    num_workers=args.num_workers,
                                    pin_memory=True)
        for camera_name in eval_cameras
    }

    use_detr = getattr(
        localnet.module if hasattr(localnet, 'module') else localnet,
        'use_detr_head', False)

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if is_main_process():
            logging.info('\n' + '=' * 50)
            logging.info(f'Epoch {epoch + 1}/{args.epochs}')
            logging.info('=' * 50)

        train_results = train_unified(epoch,
                                      localnet,
                                      train_data,
                                      optimizer,
                                      anchors,
                                      shift_epoch,
                                      args,
                                      sensor_aug_cfg=sensor_aug_cfg)
        scheduler.step()
        bnm_scheduler.step()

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
            if args.use_grl:
                tb.add_scalar('train_loss/domain_loss',
                              train_results['domain_loss'], epoch)
                logging.info(
                    f'  Domain Loss: {train_results["domain_loss"]:.4f}')

        camera_results = {}
        for camera_name in eval_cameras:
            logging.info(f'Validating on {camera_name}...')
            camera_results[camera_name] = validate_unified(
                epoch,
                anchor_nets[camera_name],
                localnet,
                val_loaders[camera_name],
                anchors,
                args,
                eval_name=camera_name,
                eval_grid_size=val_grid_sizes[camera_name])

        summary = summarize_camera_metrics(
            camera_results,
            selection_metric=args.val_selection_metric,
            gap_weight=args.val_gap_weight)

        if is_main_process():
            for camera_name in eval_cameras:
                results = camera_results[camera_name]
                score = get_graspnet_score(results)
                coverage = get_coverage_rate(results)
                log_camera_validation(tb, camera_name, results, epoch, use_detr)
                logging.info(f'[{camera_name}] Val Loss: {results["loss"]:.4f}')
                logging.info(
                    f'[{camera_name}] Score: {score:.3f}  Coverage: {coverage:.3f}'
                )
                log_match_result(results, dis_criterion, rot_criterion)

            tb.add_scalar('val/summary/mean_score', summary['mean_score'],
                          epoch)
            tb.add_scalar('val/summary/worst_score', summary['worst_score'],
                          epoch)
            tb.add_scalar('val/summary/score_gap', summary['score_gap'], epoch)
            tb.add_scalar('val/summary/selection_score',
                          summary['selection_score'], epoch)
            logging.info(
                f'Validation summary: mean={summary["mean_score"]:.3f}, '
                f'worst={summary["worst_score"]:.3f}, '
                f'gap={summary["score_gap"]:.3f}, '
                f'select({summary["selection_metric"]})={summary["selection_score"]:.3f}'
            )

            is_best = summary['selection_score'] >= best_selection_score
            if is_best:
                best_selection_score = summary['selection_score']

            checkpoint_payload = build_checkpoint_payload(
                anchor_nets, localnet, optimizer, anchors, epoch, summary,
                hggd_checkpoint_paths)
            checkpoint_payload['best_selection_score'] = best_selection_score
            torch.save(checkpoint_payload,
                       os.path.join(save_folder, 'latest.pth'))

            if epoch % save_freq == 0:
                epoch_name = (
                    f'epoch_{epoch}_select_{summary["selection_score"]:.3f}'
                    f'_worst_{summary["worst_score"]:.3f}'
                    f'_mean_{summary["mean_score"]:.3f}.pth')
                torch.save(checkpoint_payload,
                           os.path.join(save_folder, epoch_name))

            if is_best:
                torch.save(checkpoint_payload,
                           os.path.join(save_folder, 'best.pth'))
                best_name = (f'best_{summary["selection_metric"]}_'
                             f'{best_selection_score:.3f}_'
                             f'worst_{summary["worst_score"]:.3f}_'
                             f'gap_{summary["score_gap"]:.3f}.pth')
                torch.save(checkpoint_payload,
                           os.path.join(save_folder, best_name))
                logging.info('Best checkpoint updated.')

    if is_main_process():
        logging.info('Training completed!')

    if args.world_size > 1:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    run()
