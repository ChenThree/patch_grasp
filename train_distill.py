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
from torchsummary import summary
from tqdm import tqdm

from dataset.evaluation import (anchor_output_process, calculate_6d_match,
                                calculate_coverage, calculate_iou_match,
                                collision_detect, detect_2d_grasp,
                                detect_6d_grasp_multi, get_thetas_widths)
from dataset.grasp import RectGraspGroup
from dataset.graspnet_dataset import (GraspnetLocalDataset,
                                      GraspnetPointDataset, PartGraspDataset)
from dataset.pc_dataset_tools import (data_process, get_center_group_label,
                                      get_local_data_fps, get_ori_grasp_label,
                                      get_ori_local_grasp_label,
                                      process_local_data)
from models.anchornet import AnchorGraspNet
from models.distill_losses import CD, ID, DistillKL, cka
from models.localgraspnet import (PatchMultiGraspNet, PointMLDecoderGraspNet,
                                  PointMultiGraspNet)
from models.losses import compute_multicls_loss, compute_theta_width_loss
from train_utils import *

dis_criterion = 0.05
rot_criterion = 0.25
eps = 1e-6


def validate(epoch, anchornet: nn.Module, localnet: nn.Module,
             val_data: torch.utils.data.DataLoader, anchors: dict, args):
    """Run validation.

    :param net: Network
    :param val_data: Validation Dataset
    :return: Successes, Failures and Losses
    """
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
            rgbd = torch.cat([rgb.squeeze(), xyzs.squeeze()], 0)
            rgbd = F.interpolate(rgbd[None], (args.input_w, args.input_h))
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
                points,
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

            # seg local patches
            rgbd = F.pad(rgbd, ((args.patch_size // 2, args.patch_size // 2,
                                 args.patch_size // 2, args.patch_size // 2)))
            rgbd = rgbd.permute(0, 2, 3, 1)
            centers_t = torch.from_numpy(rect_gg.centers)
            # construct standard grid
            x = torch.arange(0, args.patch_size)
            grid_x, grid_y = torch.meshgrid(x, x)
            grid_idxs = torch.stack([grid_x, grid_y], -1)
            grid_idxs = grid_idxs[None] + centers_t[:, None, None]
            batch_size = len(grid_idxs)
            rgbd = rgbd.expand(batch_size, -1, -1, -1)
            grid_idxs = grid_idxs.view(batch_size, -1, 2).long()
            local_patches = rgbd[torch.arange(batch_size)[:, None],
                                 grid_idxs[..., 0], grid_idxs[..., 1]]
            local_patches = local_patches.view(batch_size, args.patch_size,
                                               args.patch_size,
                                               local_patches.shape[-1])
            # move to (0, 0, 0)
            local_patches[..., 3:] -= valid_local_centers[0][:, None, None]

            # get data time
            time_data += time() - start
            start = time()

            # get gamma and beta classification result
            if args.patch_only:
                _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                    local_patches)
            else:
                _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                    pc_group, local_patches)

            # get nearest grasp labels
            gg_labels, _ = get_center_group_label(valid_local_centers,
                                                  all_grasp_labels,
                                                  args.local_grasp_num)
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
            width_reg = width_reg.clip(-0.5, 0.5).detach().cpu().numpy()
            thetas, widths_6d = get_thetas_widths(theta_cls,
                                                  theta_offset,
                                                  width_reg,
                                                  anchor_w=args.anchor_w,
                                                  rotation_num=1)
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
            pred_grasp, pred_6d_gg = detect_6d_grasp_multi(
                thetas,
                widths_6d,
                pred,
                offset,
                valid_local_centers, (args.input_w, args.input_h),
                anchors,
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
            pred_gg, valid_mask = collision_detect(points,
                                                   pred_6d_gg,
                                                   mode='graspnet')
            pred_grasp = pred_grasp[valid_mask]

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


def train(epoch, localnet: nn.Module, localnet_t: nn.Module,
          train_data: torch.utils.data.DataLoader, optimizer: optim.Adam,
          anchors: dict, args):
    results = {
        'loss': 0,
        'losses': {},
        'multi_cls_loss': 0,
        'offset_loss': 0,
        'theta_loss': 0,
        'distill_loss': 0
    }
    valid_center_num, total_center_num = 0, 0

    optimizer.zero_grad()
    localnet.train()

    # not training teachernet
    logging.info('Attention: freeze teacher net!')
    localnet_t.eval()
    for para in localnet_t.parameters():
        para.requires_grad_(False)

    # rot and zoom for trainning
    # train_data.dataset.train()

    # log loss stat
    start = time()
    batch_idx = -1
    sum_local_loss = 0
    sum_offset_loss = 0
    sum_theta_loss = 0
    sum_theta_loss_d = {'reg_loss': 0, 'cls_loss': 0, 'width_loss': 0}
    sum_distill_loss = 0
    sum_kl_loss, sum_sim_loss = 0, 0
    sum_id_loss, sum_cd_loss = 0, 0

    data_start = time()
    data_time = 0
    for _, _, _, data_list in tqdm(train_data, desc='train', ncols=80):
        data_time += time() - data_start
        batch_idx += 1

        # load local data
        local_centers, local_patches, local_partialpcs, local_gtpcs, gg_labels, total_labels = process_local_data(
            data_list, args.group_num, args.center_num, mode='fps')

        # get xyz maps
        local_rgbs = local_patches[..., :3]
        local_xys = local_patches[..., 5:]
        local_gtzs = local_patches[..., 4:5]
        local_zs = local_patches[..., 3:4]
        local_gtxys = local_xys * local_gtzs
        local_xys *= local_zs
        local_gtpatches = torch.cat([local_rgbs, local_gtxys, local_gtzs], -1)
        local_patches = torch.cat([local_rgbs, local_xys, local_zs], -1)
        # move to (0, 0, 0)
        local_gtpatches[..., 3:] -= local_centers[:, None, None]
        local_patches[..., 3:] -= local_centers[:, None, None]

        # network
        if args.patch_only:
            feat, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                local_patches)
            with torch.no_grad():
                feat_t, pred_t, offset_t, theta_cls_t, theta_offset_t, width_reg_t = localnet_t(
                    local_gtpatches if args.use_fullpc else local_patches)
        else:
            feat, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                local_partialpcs, local_patches)
            input_pcs = local_gtpcs if args.use_fullpc else local_partialpcs
            input_patches = local_gtpatches if args.use_fullpc else local_patches
            with torch.no_grad():
                feat_t, pred_t, offset_t, theta_cls_t, theta_offset_t, width_reg_t = localnet_t(
                    input_pcs, input_patches)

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
        theta_cls = theta_cls.sigmoid().clip(eps,
                                             1 - eps).detach().cpu().numpy()
        theta_offset = theta_offset.clip(-0.5, 0.5).detach().cpu().numpy()
        width_reg = width_reg.clip(-0.5, 0.5).detach().cpu().numpy()
        thetas, _ = get_thetas_widths(theta_cls,
                                      theta_offset,
                                      width_reg,
                                      anchor_w=args.anchor_w,
                                      rotation_num=1)
        grasp_info = torch.from_numpy(thetas)[:, None].cuda()
        multi_cls_loss, offset_loss, multi_labels = compute_multicls_loss(
            pred,
            offset,
            gg_labels,
            grasp_info,
            anchors,
            args=args,
            return_labels=True)
        # get gt loss
        gt_loss = multi_cls_loss + offset_loss + theta_loss

        # distill loss
        distill_loss = torch.zeros((1, ), device='cuda')
        # kl loss
        if args.use_kl:
            # early stop
            KDLoss = DistillKL(T=args.temperature)
            loss_kl = args.kl_coef * KDLoss(pred, pred_t)
            distill_loss += loss_kl
        # feature mse
        if args.use_fitnet:
            loss_fitnet = 0
            for f, f_t in zip(feat, feat_t):
                loss_fitnet += F.mse_loss(f, f_t)
            loss_fitnet *= args.fitnet_coef
            distill_loss += loss_fitnet
        # feature similarity
        if args.use_sim:
            loss_sim = args.sim_coef * (1 - cka(feat, feat_t))
            distill_loss += loss_sim
        # instance-aware label-wise embedding distillation
        if args.use_id:
            IDLoss = ID()
            loss_id = args.id_coef * IDLoss(feat, feat_t, multi_labels)
            distill_loss += loss_id
        # class-aware label-wise embedding distillation
        if args.use_cd:
            CDLoss = CD()
            loss_cd = args.cd_coef * CDLoss(feat, feat_t, multi_labels)
            distill_loss += loss_cd

        # backward every step
        loss = gt_loss + distill_loss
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
        sum_distill_loss += distill_loss.item()
        for key in theta_losses:
            sum_theta_loss_d[key] += theta_losses[key].item()
        if args.use_kl:
            sum_kl_loss += loss_kl.item()
        if args.use_sim:
            sum_sim_loss += loss_sim.item()
        if args.use_cd:
            sum_cd_loss += loss_cd.item()
        if args.use_id:
            sum_id_loss += loss_id.item()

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
            # print gt loss stat
            log_theta_loss(epoch, batch_idx,
                           sum_theta_loss + sum_local_loss + sum_offset_loss,
                           sum_theta_loss, sum_theta_loss_d, log_batch_cnt)
            logging.info(
                f'multi_cls_loss: {sum_local_loss / log_batch_cnt:.4f}')
            logging.info(f'offset_loss: {sum_offset_loss / log_batch_cnt:.4f}')

            # kd loss stat
            logging.info(
                f'distill_loss: {sum_distill_loss / log_batch_cnt:.4f}')
            if args.use_kl:
                logging.info(f'kl_loss: {sum_kl_loss / log_batch_cnt:.4f}')
            if args.use_sim:
                logging.info(f'sim_loss: {sum_sim_loss / log_batch_cnt:.4f}')
            if args.use_id:
                logging.info(f'id_loss: {sum_id_loss / log_batch_cnt:.4f}')
            if args.use_cd:
                logging.info(f'cd_loss: {sum_cd_loss / log_batch_cnt:.4f}')

            logging.info(
                f'valid center == {valid_center_num / total_center_num:.2f}')
            # reset loss stat
            valid_center_num, total_center_num = 0, 0
            sum_local_loss = 0
            sum_offset_loss = 0
            sum_theta_loss = 0
            sum_theta_loss_d = {'reg_loss': 0, 'cls_loss': 0, 'width_loss': 0}
            sum_distill_loss = 0
            sum_kl_loss, sum_sim_loss = 0, 0
            sum_id_loss, sum_cd_loss = 0, 0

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
        results['distill_loss'] += distill_loss.item()

        data_start = time()

    # loss stat
    batch_idx += 1
    results['loss'] /= batch_idx
    results['theta_loss'] /= batch_idx
    for key in results['losses']:
        results['losses'][key] /= batch_idx
    results['multi_cls_loss'] /= batch_idx
    results['offset_loss'] /= batch_idx
    results['distill_loss'] /= batch_idx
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

    # teacher net and student net
    if args.patch_only:
        localnet = PatchMultiGraspNet(args.anchor_num**2,
                                      theta_k_cls=6,
                                      feat_dim=args.embed_dim,
                                      anchor_w=80.0)
        localnet_t = PatchMultiGraspNet(args.anchor_num**2,
                                        theta_k_cls=6,
                                        feat_dim=args.embed_dim,
                                        anchor_w=80.0)
    else:
        localnet = PointMultiGraspNet(args.anchor_num**2,
                                      theta_k_cls=6,
                                      embed_dim=args.embed_dim,
                                      dim_expansion=[4, 4],
                                      pre_blocks=[1, 1],
                                      pos_blocks=[1, 1],
                                      k_neighbors=[16, 16],
                                      reducers=[4, 4],
                                      anchor_w=80.0,
                                      mode=args.mode,
                                      patch_fusion=args.patch_fusion)
        localnet_t = PointMultiGraspNet(args.anchor_num**2,
                                        theta_k_cls=6,
                                        embed_dim=args.embed_dim,
                                        dim_expansion=[4, 4],
                                        pre_blocks=[1, 1],
                                        pos_blocks=[1, 1],
                                        k_neighbors=[16, 16],
                                        reducers=[4, 4],
                                        anchor_w=80.0,
                                        mode=args.mode,
                                        patch_fusion=args.patch_fusion)

    # print para count
    localnet_params = sum(p.numel() for p in localnet.parameters())
    logging.info(f'localnet paras == {localnet_params}')
    # print para count
    localnet_t_params = sum(p.numel() for p in localnet_t.parameters())
    logging.info(f'teacher_localnet paras == {localnet_t_params}')

    # load teacher checkpoint
    basic_ranges = torch.linspace(-1, 1, args.anchor_num + 1).cuda()
    basic_anchors = (basic_ranges[1:] + basic_ranges[:-1]) / 2
    anchors = {'gamma': basic_anchors, 'beta': basic_anchors}
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint)
        assert 'gamma' in ckpt and len(ckpt['gamma']) == args.anchor_num
        anchors['gamma'] = ckpt['gamma']
        anchors['beta'] = ckpt['beta']
        logging.info('Using saved anchors')
        logging.info('Loading pre-trained teacher network')
        localnet_t.load_state_dict(ckpt['local'], strict=False)
        logging.info('Not shifting anchors')
    else:
        raise RuntimeError('Teacher checkpoint cannot be None')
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
    # scheduler = optim.lr_scheduler.MultiStepLR(optimizer, [2, 8], 0.1)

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
        localnet_t = nn.parallel.DistributedDataParallel(localnet_t.cuda())
        # sampler
        train_sampler = torch.utils.data.distributed.DistributedSampler(Dataset)
    else:
        anchornet = nn.parallel.DataParallel(anchornet.cuda())
        localnet = nn.parallel.DataParallel(localnet.cuda())
        localnet_t = nn.parallel.DataParallel(localnet_t.cuda())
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
        train_results = train(epoch, localnet, localnet_t, train_data,
                              optimizer, anchors, args)
        scheduler.step()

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


if __name__ == '__main__':
    run()
