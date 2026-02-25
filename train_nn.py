# Training script for Point-NN based grasp network with prototype-based soft regression
import itertools
import logging
import os
from time import time

import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
from matplotlib import pyplot as plt
from PIL import Image
from thop import clever_format, profile
from tqdm import tqdm

from dataset.config import get_camera_intrinsic
from dataset.config import camera as default_camera
from dataset.evaluation import (anchor_output_process, calculate_6d_match,
                                calculate_coverage, collision_detect,
                                sample_2d_centers, detect_6d_grasp_multi,
                                get_thetas_widths)
from dataset.grasp import GraspGroup as OurGraspGroup
from dataset.grasp import RectGraspGroup
from dataset.graspnet_dataset import GraspnetPointDataset, PartGraspDataset
from dataset.pc_dataset_tools import (data_process, get_center_group_label,
                                      get_ori_grasp_label, process_local_data)
from dataset.utils import shift_anchors
from dataset.evaluation import get_rotation
from models.anchornet import AnchorGraspNet
from models.localgraspnet_nn import PointNNMultiGraspNet
from models.losses import compute_multicls_loss, compute_theta_width_loss
from models.utils import BNMomentumScheduler
from train_utils import *

dis_criterion = 0.05
rot_criterion = 0.25
eps = 1e-6


def validate(epoch, anchornet: nn.Module, localnet: nn.Module,
             val_data: torch.utils.data.DataLoader, anchors: dict, args):
    """Validation function for Point-NN based grasp network."""
    fixed_grid_size = args.grid_size
    fixed_center_num = 48

    # Network eval mode
    anchornet.eval()
    localnet.eval()
    val_data.dataset.eval()

    results = {
        'correct': 0,
        'total': 0,
        'loss': 0,
        'losses': {},
        'multi_cls_loss': 0,
        'offset_loss': 0,
        'theta_loss': 0,
        'cover_cnt': 0,
        'label_cnt': 0
    }
    valid_center_num, total_center_num = 0, 0
    for scale_factor in eval_scale:
        thre_dis = dis_criterion * scale_factor
        thre_rot = rot_criterion * scale_factor
        results[f'grasp_{scale_factor}'] = np.zeros((2, ))
        results[f'trans_{thre_dis}'] = np.zeros((2, ))
        results[f'rot_{thre_rot}'] = np.zeros((2, ))

    batch_idx = -1
    with torch.no_grad():
        for anchor_data, rgb, depth, grasppaths, gtdepth, fullpcs, cameras in tqdm(
                val_data, desc='valid', ncols=80, disable=not is_main_process()):
            batch_idx += 1
            camera = cameras[0]
            rgb, depth, gtdepth = rgb.cuda(), depth.cuda(), gtdepth.cuda()
            
            # Get scene points
            points, _, _ = val_data.dataset.helper.to_scene_points(
                rgb, depth, include_rgb=False)
            gtpcs, _, _ = val_data.dataset.helper.to_scene_points(
                rgb, gtdepth, include_rgb=False)
            xyzs = val_data.dataset.helper.to_xyz_maps(
                depth, vanilla=args.use_vanilla_coord)
            gtxyzs = val_data.dataset.helper.to_xyz_maps(
                gtdepth, vanilla=args.use_vanilla_coord)
            
            # Get RGBD input
            if args.use_fullpc:
                rgbd = torch.cat([rgb.squeeze(), gtxyzs.squeeze()], 0)
            else:
                rgbd = torch.cat([rgb.squeeze(), xyzs.squeeze()], 0)
            
            # Get labels
            gg_ori_labels = get_ori_grasp_label(grasppaths)
            all_grasp_labels = []
            for grasppath in grasppaths:
                all_grasp_labels.append(np.load(grasppath))

            # 2D prediction
            x, y, _, _, _ = anchor_data
            x = x.cuda()
            pred_2d, _ = anchornet(x)
            loc_map, cls_mask, theta_offset, depth_offset, width_offset = \
                anchor_output_process(*pred_2d, sigma=args.sigma)

            # Detect 2D grasp (x, y, theta)
            rect_gg = sample_2d_centers(loc_map,
                                        grid_size=fixed_grid_size,
                                        center_num=fixed_center_num,
                                        grasp_nms=fixed_grid_size)

            if rect_gg.size == 0:
                print('No 2d grasp found')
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
                print('No partial point clouds')
                continue

            # Grid sample to downsample and get patches
            _, w, h = rgbd.shape
            x = torch.linspace(0,
                               1,
                               args.patch_size,
                               device='cuda',
                               dtype=torch.float32)
            grid_x, grid_y = torch.meshgrid(x, x)
            grid_idxs = torch.stack([grid_x, grid_y], -1) - 0.5
            ratio = w / args.input_w
            centers_t = ratio * torch.from_numpy(rect_gg.centers).cuda()
            grid_idxs = grid_idxs[None].expand(len(centers_t), -1, -1, -1)
            if args.adaptive_patch:
                intrinsics = get_camera_intrinsic(camera)
                fx = intrinsics[0, 0]
                radius = torch.full((len(centers_t), ), 0.10, device='cuda')
                radius *= 2 * fx / valid_local_centers[0][:, 2]
                grid_idxs = grid_idxs * radius[:, None, None, None]
            else:
                grid_idxs = grid_idxs * args.patch_size * ratio
            grid_idxs = grid_idxs + torch.flip(centers_t[:, None, None], [-1])
            grid_idxs = grid_idxs / torch.FloatTensor([(h - 1),
                                                       (w - 1)]).cuda() * 2 - 1
            local_patches = F.grid_sample(rgbd[None].expand(
                len(centers_t), -1, -1, -1),
                                          grid_idxs,
                                          mode='nearest',
                                          align_corners=False)
            local_patches = local_patches.permute(0, 3, 2, 1).contiguous()

            # Normalize space
            if args.norm_space:
                mask = (local_patches[..., -1:] > 0)
                patch_centers = valid_local_centers[0][:, None, None]
                patch_centers = patch_centers.expand(-1, args.patch_size,
                                                     args.patch_size, -1)
                local_patches[..., 3:] -= mask * patch_centers
                if args.use_vanilla_coord:
                    local_patches[..., 3] /= args.anchor_w / 1e3
                else:
                    local_patches[..., 3:] /= args.anchor_w / 1e3

            # Get predictions from local network
            # Use prototype-based soft regression during validation
            if args.patch_only:
                _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                    local_patches, use_prototype=args.use_prototype)
            else:
                # For Point-NN, we use patch points as input
                pc_group = local_patches.view(len(local_patches), -1,
                                              6).contiguous()
                _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                    pc_group, use_prototype=args.use_prototype)

            # Get nearest grasp labels
            gg_labels, _ = get_center_group_label(valid_local_centers,
                                                  all_grasp_labels,
                                                  args.local_grasp_num,
                                                  dis=args.alpha)
            total_center_num += len(gg_labels)
            for gg in gg_labels:
                valid_center_num += len(gg) > 0

            # Get theta loss
            theta_lossd = compute_theta_width_loss(theta_cls,
                                                   theta_offset,
                                                   width_reg,
                                                   gg_labels,
                                                   anchor_w=args.anchor_w)
            theta_loss = theta_lossd['loss']
            theta_losses = theta_lossd['losses']

            # Postprocess
            theta_cls_sigmoid = theta_cls.sigmoid().clip(eps, 1 - eps)
            theta_cls_np = theta_cls_sigmoid.detach().cpu().numpy()
            theta_offset_np = theta_offset.clip(-0.5, 0.5).detach().cpu().numpy()
            width_reg_np = width_reg.detach().cpu().numpy()
            thetas, widths_6d = get_thetas_widths(theta_cls_np,
                                                  theta_offset_np,
                                                  width_reg_np,
                                                  anchor_w=args.anchor_w,
                                                  rotation_num=1)
            thetas = thetas.squeeze()
            widths_6d = widths_6d.squeeze()
            grasp_info = torch.from_numpy(thetas)[:, None].cuda()

            # Get 6d grasp
            rect_gg.thetas = thetas
            pred_grasp, pred_6d_gg = detect_6d_grasp_multi(camera,
                                                           thetas,
                                                           widths_6d,
                                                           pred,
                                                           offset,
                                                           valid_local_centers,
                                                           anchors,
                                                           alpha=args.alpha,
                                                           k=args.local_k)
            pred_grasp = torch.from_numpy(pred_grasp).to(device='cuda',
                                                         dtype=torch.float32)

            # Get loss
            multi_cls_loss, offset_loss = compute_multicls_loss(pred,
                                                                offset,
                                                                gg_labels,
                                                                grasp_info,
                                                                anchors,
                                                                args=args)

            points = points.squeeze()

            # Collision detection
            if args.collision_detect:
                pred_gg, valid_mask = collision_detect(points,
                                                       pred_6d_gg,
                                                       mode='graspnet')
                pred_grasp = pred_grasp[valid_mask]
            else:
                pred_gg = pred_6d_gg

            # Get gt valid_mask
            _, gt_valid_mask = collision_detect(fullpcs.cuda().squeeze(),
                                                pred_gg,
                                                mode='graspnet')
            pred_grasp_no_colli = pred_grasp[gt_valid_mask]

            # Calculate distance to evaluate grasp quality
            gg_ori_labels = get_ori_grasp_label(grasppaths)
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

            # Calculate coverage rate
            cover_cnt = calculate_coverage(pred_grasp_no_colli, gg_ori_labels)
            results['cover_cnt'] += cover_cnt
            results['label_cnt'] += len(gg_ori_labels)

            # Tensorboard record
            loss = theta_loss + multi_cls_loss + offset_loss
            results['loss'] += loss.item()
            results['theta_loss'] += theta_loss.item()
            results['multi_cls_loss'] += multi_cls_loss.item()
            results['offset_loss'] += offset_loss.item()
            for ln, l in theta_losses.items():
                if ln not in results['losses']:
                    results['losses'][ln] = 0
                results['losses'][ln] += l.item()

    # Center stat
    if total_center_num > 0:
        logging.info(
            f'valid center == {valid_center_num / total_center_num:.2f}')

    # Loss stat
    results['loss'] /= batch_idx
    results['theta_loss'] /= batch_idx
    results['multi_cls_loss'] /= batch_idx
    results['offset_loss'] /= batch_idx
    for ln, l in theta_losses.items():
        results['losses'][ln] /= batch_idx
    return results


def train(epoch, localnet: nn.Module, train_data: torch.utils.data.DataLoader,
          optimizer: optim.Adam, anchors: dict, shift_epoch, args):
    """Training function for Point-NN based grasp network.
    
    During training, we:
    1. Extract non-parametric features using Point-NN
    2. Update memory bank with (feature, target) pairs
    3. Train parametric heads for theta classification
    4. Periodically warm up prototype-based soft regression
    """
    results = {
        'loss': 0,
        'losses': {},
        'multi_cls_loss': 0,
        'offset_loss': 0,
        'theta_loss': 0,
    }
    valid_center_num, total_center_num = 0, 0

    optimizer.zero_grad()
    localnet.train()

    start = time()
    batch_idx = -1
    sum_local_loss = 0
    sum_offset_loss = 0
    sum_theta_loss = 0
    sum_acc = 0
    sum_theta_loss_d = {'reg_loss': 0, 'cls_loss': 0, 'width_loss': 0}

    cur_labels = torch.zeros((0, 9), dtype=torch.float32, device='cuda')

    data_start = time()
    data_time = 0
    for idxs, _, _, _, data_list, camera_list in tqdm(train_data,
                                                      desc='train',
                                                      ncols=80,
                                                      disable=not is_main_process()):
        data_time += time() - data_start
        batch_idx += 1

        # Load local data
        local_centers, local_patches, local_partialpcs, local_gtpcs, gg_labels, total_labels = process_local_data(
            data_list,
            args.group_num,
            args.center_num,
            mode='fps',
            aug_theta=args.aug_theta,
            aug_scale=args.aug_scale)

        # RGB Z GTZ XY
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

        # Interpolate to given size
        if args.patch_size != 64:
            local_patches = F.interpolate(local_patches.permute(0, 3, 1, 2),
                                          (args.patch_size, args.patch_size),
                                          mode='nearest').permute(0, 2, 3, 1)

        # Prepare input for Point-NN
        if args.patch_only:
            # Use patch points as input [B, N, 6]
            input_points = local_patches.view(len(local_patches), -1,
                                              6).contiguous()
        else:
            if args.use_fullpc:
                input_points = local_gtpcs
            else:
                input_points = local_partialpcs

        # Forward pass with memory bank update
        output = localnet.module.forward_train(input_points, update_memory=True)

        features = output['features']
        pred = output['pred']
        offset = output['offset']
        theta_cls = output['theta_cls']
        theta_offset = output['theta_offset']
        width_reg = output['width_reg']

        # Calculate valid center num
        total_center_num += len(gg_labels)
        for gg in gg_labels:
            valid_center_num += len(gg) > 0

        # Shift anchors only for first several epochs
        if epoch < shift_epoch:
            cur_labels = torch.cat([cur_labels, total_labels], 0)
            if len(cur_labels) > 1e7:
                shift_start = time()
                old_gammas = anchors['gamma'].clone()
                old_betas = anchors['beta'].clone()
                anchors = shift_anchors(cur_labels.cpu(), anchors)
                error = (old_gammas - anchors['gamma']).abs().sum()
                error += (old_betas - anchors['beta']).abs().sum()
                print(f'shift error == {error:.5f}')
                print(f'shift time == {time() - shift_start:.3f}')
                cur_labels = torch.zeros((0, 9),
                                         dtype=torch.float32,
                                         device='cuda')

        # Get theta loss
        theta_lossd = compute_theta_width_loss(theta_cls,
                                               theta_offset,
                                               width_reg,
                                               gg_labels,
                                               anchor_w=args.anchor_w)
        theta_loss = theta_lossd['loss']
        theta_losses = theta_lossd['losses']

        # Postprocess for multi-class loss
        theta_cls_sigmoid = theta_cls.sigmoid().clip(eps, 1 - eps)
        theta_cls_np = theta_cls_sigmoid.detach().cpu().numpy()
        theta_offset_np = theta_offset.clip(-0.5, 0.5).detach().cpu().numpy()
        width_reg_np = width_reg.detach().cpu().numpy()
        thetas, _ = get_thetas_widths(theta_cls_np,
                                      theta_offset_np,
                                      width_reg_np,
                                      anchor_w=args.anchor_w,
                                      rotation_num=1)
        grasp_info = torch.from_numpy(thetas)[:, None].cuda()

        multi_cls_loss, offset_loss = compute_multicls_loss(pred,
                                                            offset,
                                                            gg_labels,
                                                            grasp_info,
                                                            anchors,
                                                            args=args)

        loss = multi_cls_loss + offset_loss + theta_loss

        # Backward every step
        loss.backward()

        # Step sum loss
        if batch_idx > 0 and batch_idx % args.step_cnt == 0:
            nn.utils.clip_grad.clip_grad_norm_(localnet.parameters(), 5.0)
            optimizer.step()
            optimizer.zero_grad()

        # Get accumulation loss
        sum_theta_loss += theta_loss.item()
        sum_local_loss += multi_cls_loss.item()
        sum_offset_loss += offset_loss.item()
        for key in theta_losses:
            sum_theta_loss_d[key] += theta_losses[key].item()

        log_batch_cnt = 800 // args.batch_size
        if batch_idx > 0 and batch_idx % log_batch_cnt == 0:
            if is_main_process():
                print('\n')
                logging.info(
                    f'{log_batch_cnt} batches using time: {time() - start:.2f} s  data time: {data_time:.2f} s'
                )
                for para in optimizer.param_groups:
                    cur_lr = para['lr']
                    break
                logging.info(f'current lr: {cur_lr:.7f}')
                data_time = 0
                start = time()
                # Print loss stat
                log_theta_loss(epoch, batch_idx,
                               sum_theta_loss + sum_local_loss + sum_offset_loss,
                               sum_theta_loss, sum_theta_loss_d, log_batch_cnt)
                logging.info(
                    f'multi_cls_loss: {sum_local_loss / log_batch_cnt:.4f}')
                logging.info(f'offset_loss: {sum_offset_loss / log_batch_cnt:.4f}')
                logging.info(
                    f'valid center == {valid_center_num / total_center_num:.2f}')
                logging.info(
                    f'memory bank size: {localnet.module.memory_bank.size}'
                    if hasattr(localnet, 'module') else
                    f'memory bank size: {localnet.memory_bank.size}')
            # Reset loss stat
            valid_center_num, total_center_num = 0, 0
            sum_local_loss = 0
            sum_offset_loss = 0
            sum_theta_loss = 0
            sum_theta_loss_d = {'reg_loss': 0, 'cls_loss': 0, 'width_loss': 0}
            sum_acc = 0

        # Train result update
        results['loss'] += theta_loss.item()
        results['loss'] += multi_cls_loss.item() + offset_loss.item()
        results['theta_loss'] += theta_loss.item()
        for key, value in theta_losses.items():
            if key not in results['losses']:
                results['losses'][key] = 0
            results['losses'][key] += value.item()
        results['multi_cls_loss'] += multi_cls_loss.item()
        results['offset_loss'] += offset_loss.item()

        data_start = time()

    # Loss stat
    batch_idx += 1
    results['loss'] /= batch_idx
    results['theta_loss'] /= batch_idx
    for key in results['losses']:
        results['losses'][key] /= batch_idx
    results['multi_cls_loss'] /= batch_idx
    results['offset_loss'] /= batch_idx
    return results


def collate_fn(data):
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
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def parse_args_nn():
    """Parse arguments with Point-NN specific parameters.
    
    Reuses the base parse_args() from train_utils which now includes nn-specific
    arguments with default values. This ensures consistency between train.py
    and train_nn.py.
    """
    from train_utils import parse_args as parse_base_args
    return parse_base_args()


def run():
    args = parse_args_nn()

    # Prepare for training
    prepare_torch(args)
    if args.rank == 0 or args.world_size <= 1:
        tb, save_folder = prepare_logger(args)

    if is_main_process():
        logging.info('Point-NN Prototype-based Soft Regression Training')
        logging.info(f'Memory bank size: {args.memory_bank_size}')
        logging.info(f'Top-k prototypes: {args.top_k_prototypes}')
        logging.info(f'Prototype temperature: {args.prototype_temp}')
        logging.info(f'Use prototype inference: {args.use_prototype}')

    # Load Dataset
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
        logging.info('Training size: {}'.format(len(Dataset)))
        logging.info('Validation size: {}'.format(len(Val_Dataset)))

    # Load the network
    if is_main_process():
        logging.info('Loading Network...')
    anchornet = AnchorGraspNet(mode=args.hggd_mode,
                               ratio=args.ratio,
                               in_dim=4,
                               anchor_k=args.anchor_k,
                               dropout=0,
                               feature_dim=128)
    
    # Create Point-NN based grasp network
    localnet = PointNNMultiGraspNet(
        k_cls=args.anchor_num**2,
        in_dim=6,
        points=args.group_num,
        theta_k_cls=6,
        embed_dim=args.embed_dim,
        anchor_w=args.anchor_w,
        dropout_p=0.2,
        use_info=args.use_info,
        memory_bank_size=args.memory_bank_size,
        top_k_prototypes=args.top_k_prototypes,
        temperature=args.prototype_temp,
        use_mlp_heads=args.use_mlp_heads)

    localnet_params = sum(p.numel() for p in localnet.parameters()
                          if p.requires_grad)
    if is_main_process():
        logging.info(f'localnet trainable params == {localnet_params}')

    # Load checkpoint if provided
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint)
        # Load model weights (memory bank now included in state_dict)
        if 'local' in ckpt:
            localnet.load_state_dict(ckpt['local'], strict=False)
            if is_main_process():
                logging.info('Loaded checkpoint!')
            if hasattr(localnet, 'memory_bank') and localnet.memory_bank.size > 0:
                if is_main_process():
                    logging.info(f'Loaded memory bank with {localnet.memory_bank.size} samples!')
        # Legacy: load memory bank from separate file if exists
        elif 'memory_bank' in ckpt and isinstance(ckpt['memory_bank'], str) and os.path.exists(ckpt['memory_bank']):
            localnet.load_memory_bank(ckpt['memory_bank'])
            if is_main_process():
                logging.info(f'Loaded memory bank from legacy format!')

    # Load saved anchors or running anchor shifting
    basic_ranges = torch.linspace(-1, 1, args.anchor_num + 1).cuda()
    basic_anchors = (basic_ranges[1:] + basic_ranges[:-1]) / 2
    anchors = {'gamma': basic_anchors, 'beta': basic_anchors}
    if args.anchor_shift:
        shift_epoch = 5
        if args.checkpoint is not None and 'gamma' in ckpt:
            assert len(ckpt['gamma']) == args.anchor_num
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
        logging.info('Loaded 2d checkpoint!')
        anchornet.load_state_dict(ckpt['anchor'])
    else:
        raise RuntimeError('HGGD checkpoint cannot be None')

    # Set optimizer
    optimizer = get_optimizer(args, localnet.parameters())
    scheduler = optim.lr_scheduler.StepLR(optimizer, args.epochs // 2, 0.1)

    # Decay Batchnorm momentum
    BN_MOMENTUM_INIT = 0.5
    BN_MOMENTUM_MAX = 0.001
    bn_lbmd = lambda it: max(BN_MOMENTUM_INIT * 0.5**
                             (int(it / 2)), BN_MOMENTUM_MAX)
    bnm_scheduler = BNMomentumScheduler(localnet,
                                        bn_lambda=bn_lbmd,
                                        last_epoch=-1)

    # Multi GPU - supports torchrun for distributed training
    if args.world_size > 1:
        # Use nccl backend for better GPU performance
        # When using torchrun, environment variables are already set
        torch.distributed.init_process_group(
            backend='nccl',
            init_method='env://' if os.environ.get('RANK') else 'tcp://127.0.0.1:23457',
            world_size=args.world_size,
            rank=args.rank)
        anchornet = nn.parallel.DistributedDataParallel(anchornet.cuda())
        localnet = nn.parallel.DistributedDataParallel(localnet.cuda())
        train_sampler = torch.utils.data.distributed.DistributedSampler(Dataset)
    else:
        anchornet = nn.parallel.DataParallel(anchornet.cuda())
        localnet = nn.parallel.DataParallel(localnet.cuda())
        train_sampler = None
    if is_main_process():
        logging.info('Done')

    # Dataloader
    g = torch.Generator()
    g.manual_seed(args.random_seed)
    train_data = torch.utils.data.DataLoader(Dataset,
                                             batch_size=args.batch_size,
                                             num_workers=args.num_workers,
                                             pin_memory=True,
                                             shuffle=(args.world_size <= 1),
                                             sampler=train_sampler,
                                             collate_fn=collate_fn,
                                             worker_init_fn=seed_worker,
                                             generator=g)
    val_data = torch.utils.data.DataLoader(Val_Dataset,
                                           batch_size=1,
                                           pin_memory=True)

    for epoch in range(args.epochs):
        if args.world_size > 1:
            train_sampler.set_epoch(epoch)
        logging.info('Beginning Epoch {:02d}'.format(epoch))
        train_results = train(epoch, localnet, train_data, optimizer, anchors,
                              shift_epoch, args)
        scheduler.step()
        bnm_scheduler.step()

        # Run Validation
        logging.info('Validating...')
        val_results = validate(epoch, anchornet, localnet, val_data, anchors,
                               args)

        # Log training losses to tensorboard
        if args.world_size <= 1 or args.rank == 0:
            tb.add_scalar('train_loss/loss', train_results['loss'], epoch)
            tb.add_scalar('train_loss/theta_loss', train_results['theta_loss'],
                          epoch)
            for n, l in train_results['losses'].items():
                tb.add_scalar('train_loss/' + n, l, epoch)
            tb.add_scalar('train_loss/multi_cls_loss',
                          train_results['multi_cls_loss'], epoch)
            tb.add_scalar('train_loss/offset_loss',
                          train_results['offset_loss'], epoch)
            log_match_result(val_results, dis_criterion, rot_criterion)

            # Save checkpoint (memory bank now included in state_dict)
            if epoch % args.save_freq == 0 and optimizer is not None:
                t_grasp, f_grasp = val_results['grasp_0.2']
                acc = t_grasp / (t_grasp + f_grasp)
                tb.add_scalar('score', acc, epoch)
                
                torch.save(
                    {
                        'anchor': anchornet.module.state_dict(),
                        'local': localnet.module.state_dict()
                        if hasattr(localnet, 'module') else localnet.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'gamma': anchors['gamma'],
                        'beta': anchors['beta'],
                    },
                    os.path.join(
                        save_folder,
                        f'epoch_{epoch}_acc_{acc:.3f}_cover_{val_results["cover_cnt"] / val_results["label_cnt"]:.3f}'
                    ))

    # Multi GPU
    if args.world_size > 1:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    run()
