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
from models.localgraspnet import LinearLNReLU, PatchMultiGraspNet, PointMultiGraspNet
from models.gradient_reversal import GradientReversal
from models.losses import compute_multicls_loss, compute_theta_width_loss
from models.utils import BNMomentumScheduler
from train_utils import *

dis_criterion = 0.05
rot_criterion = 0.25
eps = 1e-6


def validate(epoch, anchornet: nn.Module, localnet: nn.Module,
             val_data: torch.utils.data.DataLoader, anchors: dict, args):
    fixed_grid_size = args.grid_size
    fixed_center_num = 48

    # network eval mode
    anchornet.eval()
    localnet.eval()
    # stop rot and zoom for validation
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

    # stop rot and zoom for validation
    batch_idx = -1
    with torch.no_grad():
        for anchor_data, rgb, depth, grasppaths, gtdepth, fullpcs, cameras in tqdm(
                val_data, desc='valid', ncols=80,
                disable=not is_main_process()):
            batch_idx += 1
            camera = cameras[0]
            rgb, depth, gtdepth = rgb.cuda(), depth.cuda(), gtdepth.cuda()
            # get scene points
            points, _, _ = val_data.dataset.helper.to_scene_points(
                rgb, depth, include_rgb=False)
            gtpcs, _, _ = val_data.dataset.helper.to_scene_points(
                rgb, gtdepth, include_rgb=False)
            # get xyz maps
            xyzs = val_data.dataset.helper.to_xyz_maps(
                depth, vanilla=args.use_vanilla_coord)
            gtxyzs = val_data.dataset.helper.to_xyz_maps(
                gtdepth, vanilla=args.use_vanilla_coord)
            # seg local patches
            # Build rgbd to match training format [RGB, Z, Z_gt, XY_base]
            # Training patches format: [rgb(3), z(1), z_gt(1), xy_base(2)] = 7 channels
            # Use points_x/y (original resolution) to match training data generation
            base_xy = val_data.dataset.helper.points_x.cuda(), \
                      val_data.dataset.helper.points_y.cuda()
            # Upsample rgb to match xyzs resolution (1280x720)
            # rgb: [B, 3, H, W] -> rgb_upsampled: [B, 3, H, W]
            rgb_upsampled = F.interpolate(rgb,
                                          size=xyzs.shape[2:],
                                          mode='bilinear',
                                          align_corners=False)
            # Expand base_xy to match batch size and add channel dimension
            # base_xy[0/1]: [H, W] -> [B, 1, H, W]
            B = rgb.shape[0]
            base_x_expanded = base_xy[0][None, None].expand(B, 1, -1, -1)
            base_y_expanded = base_xy[1][None, None].expand(B, 1, -1, -1)
            if args.use_fullpc:
                # Use ground truth depth for Z
                rgbd = torch.cat(
                    [
                        rgb_upsampled,  # [B, 3, H, W] RGB
                        gtxyzs[:, 2:3],  # [B, 1, H, W] Z_gt
                        gtxyzs[:, 2:3],  # [B, 1, H, W] Z_gt
                        base_x_expanded,  # [B, 1, H, W] X_base
                        base_y_expanded  # [B, 1, H, W] Y_base
                    ],
                    1)  # concat along channel dim
            else:
                rgbd = torch.cat(
                    [
                        rgb_upsampled,  # [B, 3, H, W] RGB
                        xyzs[:, 2:3],  # [B, 1, H, W] Z
                        gtxyzs[:, 2:3],  # [B, 1, H, W] Z_gt
                        base_x_expanded,  # [B, 1, H, W] X_base
                        base_y_expanded  # [B, 1, H, W] Y_base
                    ],
                    1)  # concat along channel dim
            # get labels
            gg_ori_labels = get_ori_grasp_label(grasppaths)
            all_grasp_labels = []
            for grasppath in grasppaths:
                all_grasp_labels.append(np.load(grasppath))

            # 2d prediction
            x, y, _, _, _ = anchor_data

            x = x.cuda()
            pred_2d, _ = anchornet(x)

            loc_map, cls_mask, theta_offset, depth_offset, width_offset = \
                anchor_output_process(*pred_2d, sigma=args.sigma)

            # detect 2d grasp (x, y, theta)
            rect_gg = sample_2d_centers(loc_map,
                                        grid_size=fixed_grid_size,
                                        center_num=fixed_center_num,
                                        grasp_nms=fixed_grid_size)

            # check 2d result
            if rect_gg.size == 0:
                print('No 2d grasp found')
                continue

            # seg local pcs
            rect_ggs = [rect_gg]
            pc_group, valid_local_centers, _, _, _, _ = data_process(
                gtpcs.cuda() if args.use_fullpc else points,
                depth.cuda(),
                rect_ggs,
                args.center_num,
                args.group_num, (args.input_w, args.input_h),
                grasp_widths=np.full((len(rect_gg), ), 0.10),
                is_training=False)
            rect_gg = rect_ggs[0]  # maybe modify in data process

            # check pc_group
            if pc_group.shape[0] == 0:
                print('No partial point clouds')
                continue

            # using grid sample to downsample and get patches
            # rgbd is 4D: [B, C, H, W]
            _, _, w, h = rgbd.shape
            # construct standard grid
            x = torch.linspace(0,
                               1,
                               args.patch_size,
                               device='cuda',
                               dtype=torch.float32)
            grid_x, grid_y = torch.meshgrid(x, x)
            grid_idxs = torch.stack([grid_x, grid_y], -1) - 0.5  # centering
            # move to corresponding centers
            ratio = w / args.input_w
            centers_t = ratio * torch.from_numpy(rect_gg.centers).cuda()  # N, 2
            # calculate grid pos in original image
            grid_idxs = grid_idxs[None].expand(len(centers_t), -1, -1, -1)
            if args.adaptive_patch:
                # adaptive radius
                intrinsics = get_camera_intrinsic(camera)
                fx = intrinsics[0, 0]
                radius = torch.full((len(centers_t), ), 0.10, device='cuda')
                # radius = 0.06 * torch.rand(len(centers_t), device='cuda') + 0.06
                radius *= 2 * fx / valid_local_centers[0][:, 2]  # in ori image
                grid_idxs = grid_idxs * radius[:, None, None,
                                               None]  # B, S, S, 2 * B, 1, 1, 1
            else:
                # get same grid size in the original image
                grid_idxs = grid_idxs * args.patch_size * ratio
            # move to coresponding centers
            grid_idxs = grid_idxs + torch.flip(centers_t[:, None, None],
                                               [-1])  # B, S, S, 2 + B, 1, 1, 2
            # normalize to [-1, 1]
            grid_idxs = grid_idxs / torch.FloatTensor([(h - 1),
                                                       (w - 1)]).cuda() * 2 - 1
            # rgbd: [B, 7, H, W], expand to match number of centers
            # grid_idxs: [N, S, S, 2] where N is number of centers
            local_patches = F.grid_sample(rgbd.expand(len(centers_t), -1, -1,
                                                      -1),
                                          grid_idxs,
                                          mode='nearest',
                                          align_corners=False)
            # local_patches: [N, 7, S, S] -> [N, S, S, 7]
            local_patches = local_patches.permute(0, 2, 3, 1).contiguous()

            # Reconstruct patches to match training format [rgb, xy, z]
            # local_patches from grid_sample: [rgb(3), z(1), z_gt(1), xy_base(2)] = 7 channels
            # Format: [0:3 RGB, 3:4 Z, 4:5 Z_gt, 5:7 XY_base]
            local_rgbs = local_patches[..., :3]
            if args.use_fullpc:
                local_zs = local_patches[..., 4:5]  # Use Z_gt
            else:
                local_zs = local_patches[..., 3:4]  # Use Z
            local_xys = local_patches[..., 5:7]  # XY_base
            if not args.use_vanilla_coord:
                local_xys = local_xys * local_zs
            local_patches = torch.cat([local_rgbs, local_xys, local_zs], -1)

            # norm space
            if args.norm_space:
                # move to (0, 0, 0)
                mask = (local_patches[..., -1:] > 0)
                patch_centers = valid_local_centers[0][:, None, None]
                patch_centers = patch_centers.expand(-1, args.patch_size,
                                                     args.patch_size, -1)
                local_patches[..., 3:] -= mask * patch_centers
                # grid size in real = 2 * augmented_width
                if args.use_vanilla_coord:
                    local_patches[..., 3] /= args.anchor_w / 1e3
                else:
                    local_patches[..., 3:] /= args.anchor_w / 1e3

            # get gamma and beta classification result
            if args.patch_only:
                _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                    local_patches)
            elif args.use_patchpc:
                pc_group = local_patches.view(len(local_patches), -1,
                                              6).contiguous()
                _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                    pc_group, local_patches)
            else:
                _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                    pc_group, local_patches)

            # get nearest grasp labels
            gg_labels, _ = get_center_group_label(valid_local_centers,
                                                  all_grasp_labels,
                                                  args.local_grasp_num,
                                                  dis=args.alpha)
            # get center valid stats
            total_center_num += len(gg_labels)
            for gg in gg_labels:
                valid_center_num += len(gg) > 0

            # get theta loss
            theta_lossd = compute_theta_width_loss(theta_cls,
                                                   theta_offset,
                                                   width_reg,
                                                   gg_labels,
                                                   anchor_w=args.anchor_w)
            theta_loss = theta_lossd['loss']
            theta_losses = theta_lossd['losses']

            # postprocess
            theta_cls = theta_cls.sigmoid().clip(eps, 1 -
                                                 eps).detach().cpu().numpy()
            theta_offset = theta_offset.clip(-0.5, 0.5).detach().cpu().numpy()
            width_reg = width_reg.detach().cpu().numpy()
            thetas, widths_6d = get_thetas_widths(theta_cls,
                                                  theta_offset,
                                                  width_reg,
                                                  anchor_w=args.anchor_w,
                                                  rotation_num=1)
            thetas = thetas.squeeze()
            widths_6d = widths_6d.squeeze()
            grasp_info = torch.from_numpy(thetas)[:, None].cuda()

            # get 6d grasp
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

            # get loss
            multi_cls_loss, offset_loss = compute_multicls_loss(pred,
                                                                offset,
                                                                gg_labels,
                                                                grasp_info,
                                                                anchors,
                                                                args=args)

            # batch_size == 1 when valid
            points = points.squeeze()

            # collision detects
            if args.collision_detect:
                pred_gg, valid_mask = collision_detect(points,
                                                       pred_6d_gg,
                                                       mode='graspnet')
                pred_grasp = pred_grasp[valid_mask]
            else:
                pred_gg = pred_6d_gg

            # get gt valid_mask
            _, gt_valid_mask = collision_detect(fullpcs.cuda().squeeze(),
                                                pred_gg,
                                                mode='graspnet')
            pred_grasp_no_colli = pred_grasp[gt_valid_mask]

            # cal distance to evaluate grasp quality
            # multi scale thresold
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

            # cal coverage rate
            cover_cnt = calculate_coverage(pred_grasp_no_colli, gg_ori_labels)
            results['cover_cnt'] += cover_cnt
            results['label_cnt'] += len(gg_ori_labels)

            # tensorboard record
            loss = theta_loss + multi_cls_loss + offset_loss
            results['loss'] += loss.item()
            results['theta_loss'] += theta_loss.item()
            results['multi_cls_loss'] += multi_cls_loss.item()
            results['offset_loss'] += offset_loss.item()
            for ln, l in theta_losses.items():
                if ln not in results['losses']:
                    results['losses'][ln] = 0
                results['losses'][ln] += l.item()

    # center stat
    if total_center_num > 0:
        logging.info(
            f'valid center == {valid_center_num / total_center_num:.2f}')

    # loss stat
    results['loss'] /= batch_idx
    results['theta_loss'] /= batch_idx
    results['multi_cls_loss'] /= batch_idx
    results['offset_loss'] /= batch_idx
    for ln, l in theta_losses.items():
        results['losses'][ln] /= batch_idx
    return results


def train(epoch, localnet: nn.Module, train_data: torch.utils.data.DataLoader,
          optimizer: optim.Adam, anchors: dict, shift_epoch, args):
    """Run one training epoch.

    :param epoch: Current epoch
    :param net: Network
    :param train_data: Training Dataset
    :param optimizer: Optimizer
    :param batches_per_epoch: Data batches to train on
    :param vis: Visualise training progress
    :return: Average Losses for Epoch
    """
    results = {
        'loss': 0,
        'losses': {},
        'multi_cls_loss': 0,
        'offset_loss': 0,
        'theta_loss': 0,
        'domain_loss': 0
    }
    valid_center_num, total_center_num = 0, 0

    optimizer.zero_grad()
    localnet.train()

    # rot and zoom for trainning
    # train_data.dataset.train()

    # log loss stat
    start = time()
    batch_idx = -1
    sum_local_loss = 0
    sum_offset_loss = 0
    sum_theta_loss = 0
    sum_domain_loss = 0
    sum_acc = 0
    sum_theta_loss_d = {'reg_loss': 0, 'cls_loss': 0, 'width_loss': 0}

    # for anchor shift
    cur_labels = torch.zeros((0, 9), dtype=torch.float32, device='cuda')

    data_start = time()
    data_time = 0
    for idxs, _, _, _, data_list, camera_list in tqdm(
            train_data, desc='train', ncols=80, disable=not is_main_process()):
        # print(camera_list)
        data_time += time() - data_start
        batch_idx += 1

        # load local data
        local_centers, local_patches, local_partialpcs, local_gtpcs, gg_labels, total_labels = process_local_data(
            data_list,
            args.group_num,
            args.center_num,
            mode='fps',
            aug_theta=args.aug_theta,
            aug_scale=args.aug_scale)

        # rgb z gtz xy
        local_rgbs = local_patches[..., :3]
        local_xys = local_patches[..., 5:]
        if args.use_fullpc:
            local_zs = local_patches[..., 4:5]
        else:
            local_zs = local_patches[..., 3:4]
        if not args.use_vanilla_coord:
            local_xys *= local_zs
        local_patches = torch.cat([local_rgbs, local_xys, local_zs], -1)

        # norm space
        if args.norm_space:
            # move to (0, 0, 0)
            mask = (local_zs > 0)
            patch_centers = local_centers[:, None,
                                          None].expand(-1,
                                                       local_patches.shape[1],
                                                       local_patches.shape[2],
                                                       -1)
            # patch_centers = local_patches[..., 3:].mean(1, keepdim=True)
            local_patches[..., 3:] -= mask * patch_centers
            # grid size in real = 2 * augmented_width
            # grid size in pixel = 2 * fx * augmented_width / center_depth
            if args.use_vanilla_coord:
                local_patches[..., 3] /= args.anchor_w / 1e3
            else:
                local_patches[..., 3:] /= args.anchor_w / 1e3

        # vis
        # for idx in range(len(local_patches)):
        #     print(idx)
        # idx = 9
        # plt.subplot(221)
        # plt.imshow(local_patches[idx, ..., :3].cpu().numpy())
        # plt.subplot(222)
        # plt.imshow(local_patches[idx, ..., 3].cpu().numpy())
        # plt.subplot(223)
        # plt.imshow(local_patches[idx, ..., 4].cpu().numpy())
        # plt.subplot(224)
        # plt.imshow(local_patches[idx, ..., 5].cpu().numpy())
        # plt.show()
        # gg_label = gg_labels[idx]
        # print(len(gg_label))
        # gg = OurGraspGroup(translations=gg_label[:, :3],
        #                    rotations=get_rotation(gg_label[:, 3],
        #                                           gg_label[:, 4], gg_label[:,
        #                                                                    5]),
        #                    widths=gg_label[:, -1])
        # print(gg_label)
        # grasp_geo = gg.to_open3d_geometry_list()
        # cloud = local_patches[idx, ..., 3:].view(-1, 3).cpu().numpy()
        # rgb = local_patches[idx, ..., :3].view(-1, 3).cpu().numpy()
        # vispc = o3d.geometry.PointCloud()
        # vispc.points = o3d.utility.Vector3dVector(cloud)
        # vispc.colors = o3d.utility.Vector3dVector(rgb)
        # o3d.visualization.draw_geometries([vispc])

        # interpolate to given size
        if args.patch_size != 64:
            local_patches = F.interpolate(local_patches.permute(0, 3, 1, 2),
                                          (args.patch_size, args.patch_size),
                                          mode='nearest').permute(0, 2, 3, 1)
        # network
        if args.patch_only:
            if args.use_grl:
                features, pred, offset, theta_cls, theta_offset, width_reg, source_cls = localnet(
                    local_patches)
            else:
                features, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                    local_patches)
        else:
            if args.use_fullpc:
                input_pcs = local_gtpcs
            elif args.use_patchpc:
                input_pcs = local_patches.view(len(local_patches), -1,
                                               6).contiguous()
            else:
                input_pcs = local_partialpcs
            if args.use_grl:
                features, pred, offset, theta_cls, theta_offset, width_reg, source_cls = localnet(
                    input_pcs, local_patches)
            else:
                features, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                    input_pcs, local_patches)

        # cal valid center num
        total_center_num += len(gg_labels)
        for gg in gg_labels:
            valid_center_num += len(gg) > 0

        # shift anchors only for first serveral epochs
        if epoch < shift_epoch:
            # only use cur_labels due to only local grasp labels
            cur_labels = torch.cat([cur_labels, total_labels], 0)
            if len(cur_labels) > 1e7:
                shift_start = time()
                old_gammas = anchors['gamma'].clone()
                old_betas = anchors['beta'].clone()
                anchors = shift_anchors(cur_labels.cpu(), anchors)
                # get shift error
                error = (old_gammas - anchors['gamma']).abs().sum()
                error += (old_betas - anchors['beta']).abs().sum()
                print(f'shift error == {error:.5f}')
                print(f'shift time == {time() - shift_start:.3f}')
                cur_labels = torch.zeros((0, 9),
                                         dtype=torch.float32,
                                         device='cuda')
                # stop when stable
                # if error < 1e-2:
                #     shift_epoch = 0

        # get theta loss
        theta_lossd = compute_theta_width_loss(theta_cls,
                                               theta_offset,
                                               width_reg,
                                               gg_labels,
                                               anchor_w=args.anchor_w)
        theta_loss = theta_lossd['loss']
        theta_losses = theta_lossd['losses']

        # postprocess
        theta_cls = theta_cls.sigmoid().clip(eps,
                                             1 - eps).detach().cpu().numpy()
        theta_offset = theta_offset.clip(-0.5, 0.5).detach().cpu().numpy()
        width_reg = width_reg.detach().cpu().numpy()
        thetas, _ = get_thetas_widths(theta_cls,
                                      theta_offset,
                                      width_reg,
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

        # calculate source cls loss
        if args.use_grl:
            source_label = np.array([x == 'realsense' for x in camera_list])
            source_label = torch.from_numpy(source_label).cuda()
            source_label = source_label[:, None].repeat(
                1, args.center_num).flatten().long()
            # print(source_cls.shape, source_label.shape)
            grl_loss = F.cross_entropy(source_cls, source_label)
            loss += grl_loss

        # backward every step
        loss.backward()

        # step sum loss
        if batch_idx > 0 and batch_idx % args.step_cnt == 0:
            # nn.utils.clip_grad.clip_grad_value_(localnet.parameters(), 1)
            nn.utils.clip_grad.clip_grad_norm_(localnet.parameters(), 5.0)
            optimizer.step()
            optimizer.zero_grad()

        # get accumulation loss (for log_batch_cnt)
        sum_theta_loss += theta_loss.item()
        sum_local_loss += multi_cls_loss.item()
        sum_offset_loss += offset_loss.item()
        if args.use_grl:
            sum_domain_loss += grl_loss.item()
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
                # print loss stat
                log_theta_loss(
                    epoch, batch_idx,
                    sum_theta_loss + sum_local_loss + sum_offset_loss,
                    sum_theta_loss, sum_theta_loss_d, log_batch_cnt)
                logging.info(
                    f'multi_cls_loss: {sum_local_loss / log_batch_cnt:.4f}')
                logging.info(
                    f'offset_loss: {sum_offset_loss / log_batch_cnt:.4f}')
                if args.use_grl:
                    logging.info(
                        f'sum_domain_loss: {sum_domain_loss / log_batch_cnt:.4f}'
                    )
                logging.info(
                    f'valid center == {valid_center_num / total_center_num:.2f}'
                )
            # reset loss stat
            valid_center_num, total_center_num = 0, 0
            sum_local_loss = 0
            sum_offset_loss = 0
            sum_theta_loss = 0
            sum_theta_loss_d = {'reg_loss': 0, 'cls_loss': 0, 'width_loss': 0}
            sum_domain_loss = 0
            sum_acc = 0

        # train result update
        results['loss'] += theta_loss.item()
        results['loss'] += multi_cls_loss.item() + offset_loss.item()
        results['theta_loss'] += theta_loss.item()
        if args.use_grl:
            results['domain_loss'] += grl_loss.item()
        for key, value in theta_losses.items():
            if key not in results['losses']:
                results['losses'][key] = 0
            results['losses'][key] += value.item()
        results['multi_cls_loss'] += multi_cls_loss.item()
        results['offset_loss'] += offset_loss.item()

        data_start = time()

    # loss stat
    batch_idx += 1
    results['loss'] /= batch_idx
    results['theta_loss'] /= batch_idx
    for key in results['losses']:
        results['losses'][key] /= batch_idx
    results['domain_loss'] /= batch_idx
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


def run():
    args = parse_args()

    # prepare for trainning
    prepare_torch(args)
    tb, save_folder = prepare_logger(args)

    if is_main_process():
        logging.info('camera-invariant args:')
        logging.info(f'anchor_w: {args.anchor_w:.1f}')
        logging.info(f'grid_size: {args.grid_size}')
        logging.info(f'min_dis: {args.min_dis}')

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

    # load the network
    if is_main_process():
        logging.info('Loading Network...')
    anchornet = AnchorGraspNet(mode=args.hggd_mode,
                               ratio=args.ratio,
                               in_dim=4,
                               anchor_k=args.anchor_k,
                               dropout=0,
                               feature_dim=128)
    if args.patch_only:
        localnet = PatchMultiGraspNet(args.anchor_num**2,
                                      theta_k_cls=6,
                                      feat_dim=args.embed_dim,
                                      anchor_w=args.anchor_w,
                                      anchor_upsample=args.anchor_upsample,
                                      mode=args.mode,
                                      model_type=args.model_type,
                                      xyz_mode=args.xyz_mode,
                                      use_info=args.use_info,
                                      use_grl=args.use_grl)
        x = torch.randn((48, 64, 64, 6), device='cuda')
        macs, params = clever_format(profile(localnet.cuda(), inputs=(x, )),
                                     '%.3f')
        if is_main_process():
            logging.info(f'macs == {macs}  params == {params}')
    else:
        localnet = PointMultiGraspNet(args.anchor_num**2,
                                      in_dim=6,
                                      points=args.group_num,
                                      theta_k_cls=6,
                                      embed_dim=args.embed_dim,
                                      dim_expansion=[4, 4],
                                      pre_blocks=[1, 1],
                                      pos_blocks=[1, 1],
                                      k_neighbors=[16, 16],
                                      reducers=[4, 4],
                                      anchor_w=args.anchor_w,
                                      mode=args.mode)

    localnet_params = sum(p.numel() for p in localnet.parameters()
                          if p.requires_grad)
    if is_main_process():
        logging.info(f'localnet paras == {localnet_params}')

    # load checkpoint and anchors
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint)
        # localnet.load_state_dict(ckpt['local'])
        # logging.info('Loaded 6d checkpoint!')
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
    # load hggd checkpoint
    if args.hggd_checkpoint is not None:
        ckpt = torch.load(args.hggd_checkpoint)
        if is_main_process():
            logging.info('Loaded 2d checkpoint!')
        anchornet.load_state_dict(ckpt['anchor'])
    else:
        raise RuntimeError('HGGD checkpoint cannot be None')

    # set optimizer
    optimizer = get_optimizer(args, localnet.parameters())
    scheduler = optim.lr_scheduler.StepLR(optimizer, args.epochs // 2, 0.1)
    # scheduler = optim.lr_scheduler.CosineAnnealingLR(
    #     optimizer, args.epochs, eta_min=args.lr / 100, last_epoch=-1)
    # scheduler = optim.lr_scheduler.MultiStepLR(optimizer, [2, 8], 0.1)

    # Decay Batchnorm momentum from 0.5 to 0.999
    # note: pytorch's BN momentum (default 0.1)= 1 - tensorflow's BN momentum
    BN_MOMENTUM_INIT = 0.5
    BN_MOMENTUM_MAX = 0.001
    bn_lbmd = lambda it: max(BN_MOMENTUM_INIT * 0.5**
                             (int(it / 2)), BN_MOMENTUM_MAX)
    bnm_scheduler = BNMomentumScheduler(localnet,
                                        bn_lambda=bn_lbmd,
                                        last_epoch=-1)

    # get model architecture
    # print_model(args, input_channels, anchornet, save_folder)

    # multi gpu
    if args.world_size > 1:
        # network - use gloo backend by default for better compatibility
        # gloo is more stable than nccl in this environment
        backend = 'gloo' if os.environ.get('USE_NCCL') is None else 'nccl'
        torch.distributed.init_process_group(
            backend=backend,
            init_method='env://'
            if os.environ.get('RANK') else 'tcp://127.0.0.1:23456',
            world_size=args.world_size,
            rank=args.rank)
        # Synchronize all processes before creating DDP models
        torch.distributed.barrier()
        # Set device for current process (each process uses one GPU)
        torch.cuda.set_device(args.local_rank)
        anchornet = nn.parallel.DistributedDataParallel(
            anchornet.cuda(args.local_rank))
        localnet = nn.parallel.DistributedDataParallel(
            localnet.cuda(args.local_rank))
        # sampler
        train_sampler = torch.utils.data.distributed.DistributedSampler(Dataset)
    else:
        # Single process mode - use DataParallel which utilizes all visible GPUs
        # Note: DataParallel will use ALL GPUs in CUDA_VISIBLE_DEVICES, not just one
        # To use only specific GPU, set CUDA_VISIBLE_DEVICES accordingly
        anchornet = nn.parallel.DataParallel(anchornet.cuda())
        localnet = nn.parallel.DataParallel(localnet.cuda())
        train_sampler = None
    if is_main_process():
        logging.info('Done')

    # dataloader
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
        # set sampler for ddp to shuffle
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

        # Run Validation
        # Log training losses to tensorboard
        if args.world_size <= 1 or args.rank == 0:
            # Log training losses to tensorboard
            tb.add_scalar('train_loss/loss', train_results['loss'], epoch)
            tb.add_scalar('train_loss/theta_loss', train_results['theta_loss'],
                          epoch)
            for n, l in train_results['losses'].items():
                tb.add_scalar('train_loss/' + n, l, epoch)
            if args.use_grl:
                tb.add_scalar('train_loss/domain_loss',
                              train_results['domain_loss'], epoch)
            tb.add_scalar('train_loss/multi_cls_loss',
                          train_results['multi_cls_loss'], epoch)
            tb.add_scalar('train_loss/offset_loss',
                          train_results['offset_loss'], epoch)
            log_match_result(val_results, dis_criterion, rot_criterion)

            log_and_save(args,
                         tb,
                         val_results,
                         epoch,
                         anchornet,
                         localnet,
                         optimizer,
                         anchors,
                         save_folder,
                         mode='graspnet')

    # multi gpu
    if args.world_size > 1:
        # network
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    run()
