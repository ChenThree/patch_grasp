import itertools
import logging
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
from dataset.evaluation import (anchor_output_process, calculate_6d_match,
                                calculate_coverage, collision_detect,
                                detect_2d_grasp, detect_6d_grasp_multi,
                                get_thetas_widths)
from dataset.grasp import RectGraspGroup
from dataset.graspnet_dataset import GraspnetPointDataset, PartGraspDataset
from dataset.pc_dataset_tools import (data_process, get_center_group_label,
                                      get_ori_grasp_label, process_local_data)
from dataset.utils import shift_anchors
from models.anchornet import AnchorGraspNet
from models.localgraspnet import PatchMultiGraspNet, PointMultiGraspNet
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
    time_2d, time_data, time_6d, time_colli = 0, 0, 0, 0

    # stop rot and zoom for validation
    batch_idx = -1
    vis_id = [np.random.randint(0, len(val_data))]
    with torch.no_grad():
        for anchor_data, rgb, depth, grasppaths, gtdepth, fullpcs in tqdm(
                val_data, desc='valid', ncols=80):
            batch_idx += 1
            rgb, depth, gtdepth = rgb.cuda(), depth.cuda(), gtdepth.cuda()
            # get scene points
            points, _, _ = val_data.dataset.helper.to_scene_points(
                rgb, depth, include_rgb=False)
            gtpcs, _, _ = val_data.dataset.helper.to_scene_points(
                rgb, gtdepth, include_rgb=False)
            # get xyz maps
            xyzs = val_data.dataset.helper.to_xyz_maps(depth)
            gtxyzs = val_data.dataset.helper.to_xyz_maps(gtdepth)
            # seg local patches
            if args.use_fullpc:
                rgbd = torch.cat([rgb.squeeze(), gtxyzs.squeeze()], 0)
            else:
                rgbd = torch.cat([rgb.squeeze(), xyzs.squeeze()], 0)
            # get labels
            gg_ori_labels = get_ori_grasp_label(grasppaths)
            all_grasp_labels = []
            for grasppath in grasppaths:
                all_grasp_labels.append(np.load(grasppath))

            # get time
            start = time()

            # 2d prediction
            x, y, _, _, _ = anchor_data

            x = x.cuda()
            pred_2d, _ = anchornet(x)

            loc_map, cls_mask, theta_offset, depth_offset, width_offset = \
                anchor_output_process(*pred_2d, sigma=args.sigma)

            # detect 2d grasp (x, y, theta)
            rect_gg = detect_2d_grasp(loc_map,
                                      cls_mask,
                                      theta_offset,
                                      depth_offset,
                                      width_offset,
                                      ratio=args.ratio,
                                      anchor_k=args.anchor_k,
                                      anchor_w=args.anchor_w_hggd,
                                      anchor_z=args.anchor_z,
                                      mask_thre=args.heatmap_thres,
                                      center_num=fixed_center_num,
                                      grid_size=fixed_grid_size,
                                      grasp_nms=fixed_grid_size)

            # get 2d time
            time_2d += time() - start

            # convert back to np.array
            # rot should be 0, zoom should be 1
            idx = anchor_data[2].numpy().squeeze()
            rot = anchor_data[3].numpy().squeeze()
            zoom_factor = anchor_data[4].numpy().squeeze()

            # 2d bbox validation
            grasp_label = val_data.dataset.load_grasp_labels(idx)
            gt_rect_gg = RectGraspGroup()
            gt_rect_gg.load_from_dict(grasp_label)

            multi_cls_loss = 0
            offset_loss = 0

            # check 2d result
            if rect_gg.size == 0:
                print('No 2d grasp found')
                continue

            # get time
            start = time()

            # seg local pcs
            rect_ggs = [rect_gg]
            pc_group, valid_local_centers, _, _ = data_process(
                gtpcs.cuda() if args.use_fullpc else points,
                depth.cuda(),
                rect_ggs,
                args.center_num,
                args.group_num, (args.input_w, args.input_h),
                is_training=False)
            rect_gg = rect_ggs[0]  # maybe modify in data process
            # print(len(valid_local_centers), valid_local_centers[0].shape)
            # check pc_group
            if pc_group.shape[0] == 0:
                print('No partial point clouds')
                continue

            # using grid sample to downsample and get patches
            _, w, h = rgbd.shape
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
                intrinsics = get_camera_intrinsic()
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
            local_patches = F.grid_sample(rgbd[None].expand(
                len(centers_t), -1, -1, -1),
                                          grid_idxs,
                                          mode='nearest',
                                          align_corners=False)
            # move to (0, 0, 0)
            local_patches = local_patches.permute(0, 3, 2, 1).contiguous()
            mask = (local_patches[..., -1:] > 0)
            patch_centers = valid_local_centers[0][:, None, None]
            patch_centers = patch_centers.expand(-1, args.patch_size,
                                                 args.patch_size, -1)
            # patch_centers = local_patches[..., 3:].mean(1, keepdim=True)
            local_patches[..., 3:] -= mask * patch_centers

            # norm space
            if args.norm_space:
                # grid size in real = 2 * augmented_width
                # grid size in pixel = 2 * fx * augmented_width / center_depth
                local_patches[..., 3:] /= args.anchor_w / 1e3

            # get data time
            time_data += time() - start
            start = time()

            # get gamma and beta classification result
            if args.patch_only:
                _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                    local_patches)
            elif args.use_patchpc:
                pc_group = local_patches[..., 3:].view(len(local_patches), -1,
                                                       3).contiguous()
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

            # detect 6d grasp from 2d output and 6d output
            # change theta from local prediction

            # rect_gg.widths = widths_2d
            if batch_idx in vis_id:
                rgb_t = rgb.cpu().numpy().squeeze().transpose(2, 1, 0)
                plt.subplot(231)
                rect_rgb = gt_rect_gg.plot_rect_grasp_group(rgb_t, 0)
                plt.imshow(rect_rgb)
                plt.subplot(232)
                plt.imshow(anchor_data[1][0].cpu().numpy().squeeze().T,
                           cmap='jet')
                plt.subplot(233)
                plt.imshow(loc_map.squeeze().T, cmap='jet')
                plt.subplot(234)
                resized_rgb = Image.fromarray(
                    (rgb_t * 255.0).astype(np.uint8)).resize((640, 360))
                rect_rgb = rect_gg.plot_rect_grasp_group(
                    np.array(resized_rgb), 0)
                plt.imshow(rect_rgb)

                plt.subplot(235)

                rect_gg.thetas = thetas
                rect_rgb = rect_gg.plot_rect_grasp_group(
                    np.array(resized_rgb), 0)
                plt.imshow(rect_rgb)

                plt.tight_layout()
                plt.savefig('heatmap.png', dpi=400)
                # plt.show()

            rect_gg.thetas = thetas
            pred_grasp, pred_6d_gg = detect_6d_grasp_multi(thetas,
                                                           widths_6d,
                                                           pred,
                                                           offset,
                                                           valid_local_centers,
                                                           anchors,
                                                           alpha=args.alpha,
                                                           k=args.local_k)
            pred_grasp = torch.from_numpy(pred_grasp).to(device='cuda',
                                                         dtype=torch.float32)

            # get 6d time
            time_6d += time() - start

            # get loss
            cur_multi_cls_loss, cur_offset_loss = compute_multicls_loss(
                pred, offset, gg_labels, grasp_info, anchors, args=args)
            multi_cls_loss += cur_multi_cls_loss
            offset_loss += cur_offset_loss

            # get collision detect time
            start = time()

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

            # get collision detect time
            time_colli += time() - start

            # if batch_idx == vis_id:
            #     print('rect gg ==', len(pred_rect_gg))
            #     grasp_geo = pred_gg.to_open3d_geometry_list()
            #     points_all = get_scene_points(
            #         rgb.cuda(),
            #         depth.cuda(),
            #         perpoint_features,
            #         args.all_points_num,
            #         include_rgb=True).squeeze().cpu().numpy()
            #     cloud = points_all[:, :3]
            #     rgb = points_all[:, 3:6]
            #     pc = o3d.geometry.PointCloud()
            #     pc.points = o3d.utility.Vector3dVector(cloud)
            #     pc.colors = o3d.utility.Vector3dVector(rgb)
            #     o3d.visualization.draw_geometries([pc] + grasp_geo)

            # dump grasp for graspnet
            # dump_grasp(epoch, batch_idx, pred_gg,
            #            val_data.dataset.scene_list())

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

    batch_idx += 1
    # time stat
    time_2d = time_2d / batch_idx * 1000
    time_data = time_data / batch_idx * 1000
    time_6d = time_6d / batch_idx * 1000
    time_colli = time_colli / batch_idx * 1000
    logging.info('Time stats:')
    logging.info(
        f'2d: {time_2d:.3f} ms  data: {time_data:.3f} ms  6d: {time_6d:.3f} ms  colli: {time_colli:.3f} ms'
    )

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
        'theta_loss': 0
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
    sum_theta_loss_d = {'reg_loss': 0, 'cls_loss': 0, 'width_loss': 0}

    # for anchor shift
    cur_labels = torch.zeros((0, 9), dtype=torch.float32)

    data_start = time()
    data_time = 0
    for _, _, _, data_list in tqdm(train_data, desc='train', ncols=80):
        data_time += time() - data_start
        batch_idx += 1

        # load local data
        local_centers, local_patches, local_partialpcs, local_gtpcs, gg_labels, total_labels = process_local_data(
            data_list, args.group_num, args.center_num, mode='fps')

        local_rgbs = local_patches[..., :3]
        local_xys = local_patches[..., 5:]
        if args.use_fullpc:
            local_zs = local_patches[..., 4:5]
        else:
            local_zs = local_patches[..., 3:4]
        local_xys *= local_zs
        local_patches = torch.cat([local_rgbs, local_xys, local_zs], -1)
        # move to (0, 0, 0)
        mask = (local_zs > 0)
        patch_centers = local_centers[:, None,
                                      None].expand(-1, args.patch_size,
                                                   args.patch_size, -1)
        # patch_centers = local_patches[..., 3:].mean(1, keepdim=True)
        local_patches[..., 3:] -= mask * patch_centers

        # norm space
        if args.norm_space:
            # grid size in real = 2 * augmented_width
            # grid size in pixel = 2 * fx * augmented_width / center_depth
            local_patches[..., 3:] /= args.anchor_w / 1e3

        # network
        if args.patch_only:
            _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                local_patches)
        else:
            if args.use_fullpc:
                input_pcs = local_gtpcs
            elif args.use_patchpc:
                input_pcs = local_patches[..., 3:].view(len(local_patches), -1,
                                                        3).contiguous()
            else:
                input_pcs = local_partialpcs
            _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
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
                anchors = shift_anchors(cur_labels, anchors)
                # get shift error
                error = (old_gammas - anchors['gamma']).abs().sum()
                error += (old_betas - anchors['beta']).abs().sum()
                print(f'shift error == {error:.5f}')
                print(f'shift time == {time() - shift_start:.3f}')
                cur_labels = torch.zeros((0, 9), dtype=torch.float32)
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
        # suppress offset_loss
        loss = multi_cls_loss + offset_loss + theta_loss

        # backward every step
        loss.backward()

        # step sum loss
        if batch_idx > 0 and batch_idx % args.step_cnt == 0:
            nn.utils.clip_grad.clip_grad_value_(localnet.parameters(), 1)
            optimizer.step()
            optimizer.zero_grad()

        # get accumulation loss (for log_batch_cnt)
        sum_theta_loss += theta_loss.item()
        sum_local_loss += multi_cls_loss.item()
        sum_offset_loss += offset_loss.item()
        for key in theta_losses:
            sum_theta_loss_d[key] += theta_losses[key].item()

        log_batch_cnt = 800 // args.batch_size
        if batch_idx > 0 and batch_idx % log_batch_cnt == 0:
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
            log_theta_loss(epoch, batch_idx,
                           sum_theta_loss + sum_local_loss + sum_offset_loss,
                           sum_theta_loss, sum_theta_loss_d, log_batch_cnt)
            logging.info(
                f'multi_cls_loss: {sum_local_loss / log_batch_cnt:.4f}')
            logging.info(f'offset_loss: {sum_offset_loss / log_batch_cnt:.4f}')
            logging.info(
                f'valid center == {valid_center_num / total_center_num:.2f}')
            # reset loss stat
            valid_center_num, total_center_num = 0, 0
            sum_local_loss = 0
            sum_offset_loss = 0
            sum_theta_loss = 0
            sum_theta_loss_d = {'reg_loss': 0, 'cls_loss': 0, 'width_loss': 0}

        # train result update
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

    # loss stat
    batch_idx += 1
    results['loss'] /= batch_idx
    results['theta_loss'] /= batch_idx
    for key in results['losses']:
        results['losses'][key] /= batch_idx
    results['multi_cls_loss'] /= batch_idx
    results['offset_loss'] /= batch_idx
    return results


def collate_fn(data):
    rgb, depth, workspace, _ = zip(*data)
    rgb = torch.from_numpy(np.array(rgb))
    depth = torch.from_numpy(np.array(depth))
    workspace = torch.from_numpy(np.array(workspace))
    data_list = []
    for i in range(len(data)):
        data_list.append(data[i][-1])
    return rgb, depth, workspace, data_list


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def run():
    args = parse_args()

    # prepare for trainning
    prepare_torch(args)
    if args.rank == 0 or args.world_size <= 1:
        tb, save_folder = prepare_logger(args)

    logging.info('camera-invariant args:')
    logging.info(f'anchor_w: {args.anchor_w:.1f}')
    logging.info(f'grid_size: {args.grid_size}')
    logging.info(f'min_dis: {args.min_dis}')

    # Load Dataset
    logging.info('Loading Dataset...')
    sceneIds = list(range(args.scene_l, args.scene_r))
    Dataset = PartGraspDataset(args.scene_path, args.local_data_path, sceneIds,
                               args.all_points_num)
    val_list = list(range(100, 101))
    Val_Dataset = GraspnetPointDataset(args.all_points_num,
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
                                       random_zoom=False)

    logging.info('Training size: {}'.format(len(Dataset)))
    logging.info('Validation size: {}'.format(len(Val_Dataset)))

    # load the network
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
                                      anchor_w=args.anchor_w)
        x = torch.randn((48, 64, 64, 6), device='cuda')
        macs, params = clever_format(profile(localnet.cuda(), inputs=(x, )),
                                     '%.3f')
        logging.info(f'macs == {macs}  params == {params}')
    else:
        localnet = PointMultiGraspNet(args.anchor_num**2,
                                      theta_k_cls=6,
                                      embed_dim=args.embed_dim,
                                      dim_expansion=[4, 4],
                                      pre_blocks=[1, 1],
                                      pos_blocks=[1, 1],
                                      k_neighbors=[16, 16],
                                      reducers=[4, 4],
                                      anchor_w=args.anchor_w,
                                      mode=args.mode)

    # load checkpoint and anchors
    shift_epoch = 5
    basic_ranges = torch.linspace(-1, 1, args.anchor_num + 1).cuda()
    basic_anchors = (basic_ranges[1:] + basic_ranges[:-1]) / 2
    anchors = {'gamma': basic_anchors, 'beta': basic_anchors}
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint)
        assert 'gamma' in ckpt and len(ckpt['gamma']) == args.anchor_num
        anchors['gamma'] = ckpt['gamma']
        anchors['beta'] = ckpt['beta']
        shift_epoch = 0
        logging.info('Using saved anchors')
        # localnet.load_state_dict(ckpt['local'], strict=False)
        # logging.info('Loaded 6d checkpoint!')
    # load hggd checkpoint
    if args.hggd_checkpoint is not None:
        ckpt = torch.load(args.hggd_checkpoint)
        logging.info('Loading 2d checkpoint!')
        anchornet.load_state_dict(ckpt['anchor'])
    else:
        raise RuntimeError('HGGD checkpoint cannot be None')

    # set optimizer
    optimizer = get_optimizer(args, localnet.parameters())
    scheduler = optim.lr_scheduler.StepLR(optimizer, 5, 0.1)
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
        # network
        torch.distributed.init_process_group(
            backend='gloo',
            init_method='tcp://127.0.0.1:23457',
            world_size=args.world_size,
            rank=args.rank)
        anchornet = nn.parallel.DistributedDataParallel(anchornet.cuda())
        localnet = nn.parallel.DistributedDataParallel(localnet.cuda())
        # sampler
        train_sampler = torch.utils.data.distributed.DistributedSampler(Dataset)
    else:
        anchornet = nn.parallel.DataParallel(anchornet.cuda())
        localnet = nn.parallel.DataParallel(localnet.cuda())
        train_sampler = None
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
