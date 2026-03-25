import argparse
import os
import random
from time import sleep, time

import cupoch
import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader
from tqdm import tqdm
from thop import clever_format, profile

from customgraspnetAPI import Grasp as GraspNetGrasp
from customgraspnetAPI import GraspGroup as GraspNetGraspGroup
from customgraspnetAPI import GraspNet, GraspNetEval
# from z_2d_heuristic_search_plus1 import get_refined_2d_center
from dataset.config import camera, get_camera_intrinsic
from dataset.evaluation import (collision_detect, detect_6d_grasp_multi,
                                get_thetas_widths)
from dataset.grasp import Grasp
from dataset.grasp import GraspGroup as OurGraspGroup
from dataset.grasp import RectGraspGroup
from dataset.graspnet_dataset import GraspnetPointDataset, PartGraspDataset
from dataset.pc_dataset_tools import data_process, select_2d_center, center2dtopc
from heuristic_search import (get_init_2d_center, get_refined_2d_center,
                              refined_center_nms)
from models.localgraspnet import PointMultiGraspNet, PatchMultiGraspNet
from train_utils import *

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint-path', default=None)

# dataset
parser.add_argument('--dataset-path')
parser.add_argument('--scene-path')
parser.add_argument('--scene-l', type=int)
parser.add_argument('--scene-r', type=int)
parser.add_argument('--grasp-count', type=int, default=5000)
parser.add_argument('--dump-dir',
                    help='Dump dir to save outputs',
                    default='./pred/test')
parser.add_argument('--num-workers', type=int, default=4)
parser.add_argument('--fullpc-path',
                    type=str,
                    default='/data1/robotics/graspnet_fullpc/',
                    help='Path to fullpc dataset')
parser.add_argument('--gtdepth-path',
                    type=str,
                    default='/data1/robotics/graspnet_fullpc/',
                    help='Path to gtdepth dataset')
parser.add_argument('--local-data-path',
                    type=str,
                    default='/data1/robotics/local_data',
                    help='Path to local data dataset')

# 2d dataset
parser.add_argument('--input-h', type=int, default=360)
parser.add_argument('--input-w', type=int, default=640)
parser.add_argument('--sigma', type=int, default=10)
parser.add_argument('--ratio', type=int, default=8)
parser.add_argument('--anchor-k', type=int, default=6)
parser.add_argument('--anchor-w-hggd', type=float, default=75.0)
parser.add_argument('--anchor-z', type=float, default=20.0)
parser.add_argument('--min-dis', type=int, default=12)
parser.add_argument('--grid-size', type=int, default=12)
parser.add_argument('--loc-a', type=float, default=1)
parser.add_argument('--reg-b', type=float, default=5)
parser.add_argument('--cls-c', type=float, default=1)

# net
parser.add_argument('--mode',
                    type=str,
                    default='resnet',
                    help='Network backbone mode')
parser.add_argument('--model-type',
                    type=str,
                    default='small',
                    help='Network backbone size')
parser.add_argument('--xyz-mode',
                    type=str,
                    default=None,
                    help='Network xyz infomation conat mode')
parser.add_argument('--embed-dim', type=int)
parser.add_argument('--use-fullpc', action='store_true')
parser.add_argument('--use-patchpc', action='store_true')
parser.add_argument('--use-info',
                    action='store_true',
                    help='wheter use patch-pc to train')
parser.add_argument('--use-vanilla-coord',
                    action='store_true',
                    help='wheter use vanilla xy grid to train')
parser.add_argument('--anchor-w', type=float, default=100.0)
parser.add_argument('--anchor-num', type=int)

# patch
parser.add_argument('--patch-only',
                    action='store_true',
                    help='wheter use only local patches to train')
parser.add_argument('--patch-fusion',
                    action='store_true',
                    help='wheter use local patches fusion to train')
parser.add_argument('--patch-size',
                    type=int,
                    default=64,
                    help='local patch grid size')
parser.add_argument('--adaptive-patch',
                    action='store_true',
                    help='whether to use adaptive local patch grid size')
parser.add_argument('--norm-space',
                    action='store_true',
                    help='whether to use normalized space to get grasp width')
parser.add_argument('--alpha',
                    type=float,
                    default=0.02,
                    help='grasp center crop range')

# pc
parser.add_argument('--all-points-num', type=int, default=25600)
parser.add_argument('--center-num', type=int)
parser.add_argument('--group-num', type=int, default=512)
parser.add_argument('--local-grasp-num', type=int, default=1000)

# grasp detection
parser.add_argument('--collision-detect',
                    action='store_true',
                    help='wheter use collision detection')
parser.add_argument('--heatmap-thres', type=float, default=0.01)
parser.add_argument('--local-k', type=int, default=10)
parser.add_argument('--local-thres', type=float, default=0.01)
parser.add_argument('--rotation-num', type=int, default=1)

# heuristic
parser.add_argument('--init-ratio', type=int)
parser.add_argument('--stages', type=int)

# others
parser.add_argument('--logdir',
                    type=str,
                    default='./logs/',
                    help='Log directory')
parser.add_argument('--random-seed', type=int, default=123, help='Random seed')
parser.add_argument('--description',
                    type=str,
                    default='',
                    help='Logging description')

args = parser.parse_args()

eps = 1e-6


def heuristic_search(args,
                     localnet,
                     rgbd,
                     points,
                     depth,
                     upsize,
                     cur_heatmap,
                     centers,
                     idx_centers,
                     zoom_factor=None,
                     r=0.10,
                     reduce='max'):
    # random wd
    center_num = len(centers)
    if center_num > 0:
        rect_gg = RectGraspGroup(centers=centers,
                                 heights=np.full((center_num, ), 25),
                                 depths=np.full((center_num, ), 0))
        # get patch
        if args.patch_only or args.patch_fusion or args.use_patchpc:
            # only need to convert to 3d centers
            valid_local_centers, _ = center2dtopc([rect_gg],
                                                  args.center_num,
                                                  depth,
                                                  (args.input_w, args.input_h),
                                                  append_random_center=False,
                                                  is_training=False)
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
                radius = torch.full((len(centers_t), ), r, device='cuda')
                radius *= 2 * fx / valid_local_centers[0][:, 2]  # in ori image
                grid_idxs = grid_idxs * radius[:, None, None,
                                               None]  # B, S, S, 2 * B, 1, 1, 1
            else:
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
            local_patches[..., 3:] -= mask * patch_centers
        else:
            local_patches = None
            # seg local regions
            pc_group, valid_local_centers, _, _, _, _ = data_process(
                points,
                depth, [rect_gg],
                len(centers),
                args.group_num, (args.input_w, args.input_h),
                grasp_widths=np.full((center_num, ), r),
                min_points=0,
                is_training=False)

        # norm space
        if args.norm_space and local_patches is not None:
            # grid size in real = 2 * augmented_width
            # grid size in pixel = 2 * fx * augmented_width / center_depth
            local_patches[..., 3:] /= args.anchor_w / 1e3

        # get gamma and beta classification result
        if args.patch_only:
            _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                local_patches)
        else:
            if args.use_patchpc:
                input_pcs = local_patches[..., 3:].view(len(local_patches), -1,
                                                        3).contiguous()
            else:
                input_pcs = pc_group
            _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                input_pcs, local_patches)
        # get local mean score
        pred = torch.sigmoid(pred)
        if reduce == 'max':
            pred_reduced = pred.max(1)[0]
        elif reduce == 'mean':
            pred_reduced = pred.mean(1)
        # update heatmap
        refine_heatmap = cur_heatmap.copy()
        refine_heatmap = np.reshape(refine_heatmap, (-1, ), 'F')
        # effect on area
        adjust_heatmap = np.zeros(refine_heatmap.shape)
        adjust_heatmap[idx_centers] = pred_reduced.cpu().numpy(
        ) - refine_heatmap[idx_centers]
        adjust_heatmap = np.reshape(adjust_heatmap, cur_heatmap.shape, 'F')
        # attention: should multiple 0.25 to keep the correct size
        sigma = 0.25 * zoom_factor
        adjust_heatmap = zoom_factor * gaussian_filter(adjust_heatmap,
                                                       sigma=sigma)
        refine_heatmap = np.reshape(refine_heatmap, cur_heatmap.shape, 'F')
        refine_heatmap = refine_heatmap + adjust_heatmap
    else:
        valid_local_centers = [torch.zeros((0, 3), device='cuda')]
        pred = torch.zeros((0, 49), device='cuda')
        offset = torch.zeros((0, 49, 3), device='cuda')
        theta_cls = torch.zeros((0, 6), device='cuda')
        theta_offset = torch.zeros((0, 6), device='cuda')
        width_reg = torch.zeros((0, 6), device='cuda')
        refine_heatmap = cur_heatmap.copy()

    # upsampling
    new_size = (refine_heatmap.shape[1] * upsize,
                refine_heatmap.shape[0] * upsize)
    refine_heatmap_upsize = cv2.resize(refine_heatmap, new_size,
                                       cv2.INTER_LINEAR)
    return refine_heatmap_upsize, refine_heatmap, (valid_local_centers, pred,
                                                   offset, theta_cls,
                                                   theta_offset, width_reg)


def inference():
    graspnet = GraspNet(args.scene_path, camera=camera, split='test')
    sceneIds = list(range(args.scene_l, args.scene_r))
    # Create Dataset and Dataloader
    test_dataset = GraspnetPointDataset(args.all_points_num,
                                        args.dataset_path,
                                        args.scene_path,
                                        args.fullpc_path,
                                        args.gtdepth_path,
                                        args.local_data_path,
                                        sceneIds,
                                        sigma=args.sigma,
                                        ratio=args.ratio,
                                        anchor_k=args.anchor_k,
                                        anchor_z=args.anchor_z,
                                        anchor_w=args.anchor_w_hggd,
                                        grasp_count=args.grasp_count,
                                        output_size=(args.input_w,
                                                     args.input_h),
                                        random_rotate=False,
                                        random_zoom=False)

    SCENE_LIST = test_dataset.scene_list()
    test_data = DataLoader(test_dataset,
                           batch_size=1,
                           pin_memory=True,
                           num_workers=4)

    # stop rot and zoom for validation
    test_data.dataset.unaug()
    test_data.dataset.eval()

    # Init the model
    if args.patch_only:
        localnet = PatchMultiGraspNet(args.anchor_num**2,
                                      theta_k_cls=6,
                                      feat_dim=args.embed_dim,
                                      anchor_w=args.anchor_w,
                                      mode=args.mode,
                                      model_type=args.model_type,
                                      xyz_mode=args.xyz_mode,
                                      use_info=args.use_info)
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
                                      mode=args.mode,
                                      patch_fusion=args.patch_fusion)

    localnet_params = sum(p.numel() for p in localnet.parameters())
    logging.info(f'localnet paras == {localnet_params}')

    # cuda
    localnet = localnet.cuda()

    # Load checkpoint
    localnet.eval()
    checkpoint = torch.load(args.checkpoint_path)
    localnet.load_state_dict(checkpoint['local'])

    # load checkpoint
    basic_ranges = torch.linspace(-1, 1, args.anchor_num + 1).cuda()
    basic_anchors = (basic_ranges[1:] + basic_ranges[:-1]) / 2
    anchors = {'gamma': basic_anchors, 'beta': basic_anchors}
    anchors['gamma'] = checkpoint['gamma']
    anchors['beta'] = checkpoint['beta']
    logging.info('Using saved anchors')
    logging.info('-> loaded checkpoint %s ' % (args.checkpoint_path))

    random_width = np.array([0.08, 0.10, 0.12])
    random_z_offset = np.array([-20, 0, 20])
    random_combination = np.array(np.meshgrid(random_width,
                                              random_z_offset)).T.reshape(
                                                  -1, 2)

    time_init, time_iter, time_detect = 0, 0, 0
    batch_idx = -1
    vis_heatmap = False
    vis_id = []
    sum_grasp_num, sum_grasp_width = 0, 0
    with torch.no_grad():
        for anchor_data, rgb, depth, grasppaths, gtdepth, fullpcs in tqdm(
                test_data, desc='test', ncols=80):
            batch_idx += 1

            rgb, depth, gtdepth = rgb.cuda(), depth.cuda(), gtdepth.cuda()
            # get scene points
            view_points, all_points, masks, idxs = test_data.dataset.helper.to_scene_points(
                rgb, depth, include_rgb=True, with_all=True)
            points = view_points[..., :3]
            view_points = view_points.squeeze()
            gtpcs, masks, idxs = test_data.dataset.helper.to_scene_points(
                rgb, gtdepth, include_rgb=False)
            # get xyz maps
            xyzs = test_data.dataset.helper.to_xyz_maps(
                depth, vanilla=args.use_vanilla_coord)
            gtxyzs = test_data.dataset.helper.to_xyz_maps(
                gtdepth, vanilla=args.use_vanilla_coord)
            if args.use_fullpc:
                rgbd = torch.cat([rgb.squeeze(), gtxyzs.squeeze()], 0)
            else:
                rgbd = torch.cat([rgb.squeeze(), xyzs.squeeze()], 0)

            # load workspace
            scene_id = grasppaths[0].split('/')[-3].split('_')[-1]
            ann_id = grasppaths[0].split('/')[-1].split('_')[0]
            seg_mask = graspnet.loadMask(int(scene_id), camera, int(ann_id))
            workspace = graspnet.loadWorkSpace(int(scene_id), camera,
                                               int(ann_id))

            torch.cuda.synchronize()
            start = time()

            # process workspace into [min_row, min_col, max_row, max_col]
            workspace = np.array(workspace) // 2
            ratio = args.init_ratio  # short side point num
            ratio = int(
                min(workspace[3] - workspace[1], workspace[2] - workspace[0]) /
                ratio)
            res = workspace % ratio
            workspace[:2] -= res[:2]
            workspace[2:] += ratio * (res[2:] > 0) - res[2:]
            workspace[2] = np.clip(workspace[2], 0, 640 - 640 % ratio)
            workspace[3] = np.clip(workspace[3], 0, 360 - 360 % ratio)
            workspace[[0, 1]] = workspace[[1, 0]]
            workspace[[2, 3]] = workspace[[3, 2]]

            # upsize, centernum, graspnms
            # means that in curheatmap
            # sample params[i][1] points
            # then upsize to params[i][0]**2
            # finally get top-k center in params[i][2] nms pixel
            # upsize, centernum, graspnms, gridsize
            params = [[2, -1, -1, -1], [2, 32, 8, 1], [2, 32, 8, 2],
                      [2, 32, 8, 4]]
            params = params[:args.stages + 1]
            # params = [[2, -1, -1, -1]]
            centers_all = np.zeros((0, 2), dtype=np.int64)

            # get initmap of 7*7, asign values, upsize to 18*18
            upsize = params[0][0]

            init_row_num = (workspace[2] - workspace[0]) // ratio
            init_col_num = (workspace[3] - workspace[1]) // ratio
            params[0][1] = init_row_num * init_col_num
            init_centers, init_interval = get_init_2d_center(
                init_row_num, init_col_num, workspace)
            centers_all = np.concatenate([centers_all, init_centers], axis=0)
            heatmaps = []
            cur_heatmap = np.zeros((init_row_num, init_col_num))

            # first time search (grid-based)
            zoom_factor = 1
            _, cur_heatmap, output = heuristic_search(args,
                                                      localnet,
                                                      rgbd,
                                                      points,
                                                      depth,
                                                      upsize,
                                                      cur_heatmap,
                                                      init_centers,
                                                      np.arange(params[0][1]),
                                                      zoom_factor=zoom_factor)

            # update grasp raw paras
            preds = output[1]
            offsets = output[2]
            theta_clss = output[3]
            theta_offsets = output[4]
            width_regs = output[5]
            valid_local_centers = output[0][0]

            # upsample heatmap with padding (first time only)
            new_size = (cur_heatmap.shape[1] * upsize,
                        cur_heatmap.shape[0] * upsize)
            cur_heatmap = cv2.resize(cur_heatmap, new_size, cv2.INTER_LINEAR)
            heatmaps.append(np.copy(cur_heatmap))
            zoom_factor *= upsize

            if batch_idx > 0:
                torch.cuda.synchronize()
                time_init += time() - start
                start = time()

            # iterative search
            for iter in range(1, len(params)):
                # get new centers
                center_num, grasp_nms, grid_size = params[iter][1:]
                centers = select_2d_center(
                    cur_heatmap,
                    center_num * 8,  # to get enough centers
                    grid_size=grid_size,
                    use_grid_max=True,
                    overlap=0)[0]
                refined_centers, idx_centers, centers_all = refined_center_nms(
                    cur_heatmap.shape[0], centers, init_interval, zoom_factor,
                    workspace, centers_all, center_num, grasp_nms)
                # search grasp for a new iter
                upsize = params[iter][0]
                cur_heatmap, _, output = heuristic_search(
                    args,
                    localnet,
                    rgbd,
                    points,
                    depth,
                    upsize,
                    cur_heatmap,
                    refined_centers,
                    idx_centers,
                    zoom_factor=zoom_factor)
                zoom_factor *= upsize
                preds = torch.cat([preds, output[1]], 0)
                offsets = torch.cat([offsets, output[2]], 0)
                theta_clss = torch.cat([theta_clss, output[3]], 0)
                theta_offsets = torch.cat([theta_offsets, output[4]], 0)
                width_regs = torch.cat([width_regs, output[5]], 0)
                valid_local_centers = torch.cat(
                    [valid_local_centers, output[0][0]], 0)
                heatmaps.append(np.copy(cur_heatmap))

            if vis_heatmap:
                plt.figure()
                plt.imshow(heatmaps[0], cmap='jet')
                # plt.subplot(231)
                # plt.imshow(rgb_ori)
                # plt.subplot(232)
                # for point in centers_all:
                #     cv2.circle(rgb_ori, point, 4, (255, 0, 0), 2)
                # plt.imshow(rgb_ori)
                # plt.subplot(233)
                # plt.imshow(heatmaps[0], cmap='jet')
                # plt.subplot(234)
                # plt.imshow(heatmaps[1], cmap='jet')
                # plt.subplot(235)
                # plt.imshow(heatmaps[2], cmap='jet')
                # plt.subplot(236)
                # plt.imshow(heatmaps[3], cmap='jet')
                plt.savefig('heatmap.png', dpi=400)
                plt.close()
                raise RuntimeError

            if batch_idx > 0:
                time_iter += time() - start
                start = time()

            theta_clss = theta_clss.sigmoid().clip(
                eps, 1 - eps).detach().cpu().numpy().squeeze()
            theta_offsets = theta_offsets.clip(
                -0.5, 0.5).detach().cpu().numpy().squeeze()
            width_regs = width_regs.detach().cpu().numpy().squeeze()
            # get theta
            thetas, widths_6d = get_thetas_widths(theta_clss,
                                                  theta_offsets,
                                                  width_regs,
                                                  anchor_w=args.anchor_w,
                                                  rotation_num=1)

            # detect 6d grasp from 2d output and 6d output
            pred_grasp, pred_6d_gg = detect_6d_grasp_multi(
                thetas,
                widths_6d,
                preds,
                offsets, [valid_local_centers],
                anchors,
                alpha=args.alpha,
                k=args.local_k)

            # collision detect
            if args.collision_detect:
                pred_gg, valid_mask = collision_detect(
                    points.squeeze(),  # batch_size == 1 when valid
                    pred_6d_gg,
                    mode='graspnet')
                pred_grasp = pred_grasp[valid_mask]
            else:
                pred_gg = pred_6d_gg

            # Dump results for evaluation
            gg = GraspNetGraspGroup(np.zeros((len(pred_gg), 17)))
            gg.scores = pred_gg.scores
            gg.widths = pred_gg.widths
            gg.heights = pred_gg.heights
            gg.depths = pred_gg.depths
            gg.rotation_matrices = pred_gg.rotations
            gg.translations = pred_gg.translations
            gg.object_ids = np.full((len(pred_gg), ), -1)

            # gg = gg.nms(0.03, 30 / 180 * np.pi)
            # gg = gg.sort_by_score()

            pred_gg = OurGraspGroup(translations=gg.translations,
                                    rotations=gg.rotation_matrices,
                                    heights=gg.heights,
                                    widths=gg.widths,
                                    depths=gg.depths,
                                    scores=gg.scores,
                                    object_ids=gg.object_ids)
            if batch_idx > 0:
                torch.cuda.synchronize()
                time_detect += time() - start

            if batch_idx in vis_id:
                print('pred gg ==', len(pred_gg))
                grasp_geo = pred_gg.to_open3d_geometry_list()[:1]
                cloud = view_points[:, :3].cpu().numpy()
                rgb = view_points[:, 3:6].cpu().numpy()
                vispc = o3d.geometry.PointCloud()
                vispc.points = o3d.utility.Vector3dVector(cloud)
                vispc.colors = o3d.utility.Vector3dVector(rgb)

                center_meshes = []
                for center in valid_local_centers[64:80]:
                    center = center.cpu().numpy()
                    center_mesh = o3d.geometry.TriangleMesh.create_sphere(
                        0.007, 20)
                    center_mesh = center_mesh.translate(center, relative=False)
                    center_mesh = center_mesh.paint_uniform_color([1, 0, 0])
                    center_meshes.append(center_mesh)
                # recovered_pc_group = pc_group[..., :3] + valid_local_centers[0][:, None]
                recovered_pc_group = valid_local_centers[0][:, None]
                center_pc = recovered_pc_group.reshape((-1, 3))
                center_pc = torch.unique(center_pc, dim=0)
                center_vispc = o3d.geometry.PointCloud()
                center_vispc.points = o3d.utility.Vector3dVector(
                    center_pc.cpu().numpy())
                center_vispc.paint_uniform_color([0, 0, 1])

                o3d.visualization.draw_geometries([
                    vispc,
                ] + grasp_geo + center_meshes)

            log_str = f'{batch_idx // 256}:{batch_idx % 256}  pred 2d num: {len(preds)}'
            log_str += f'\npred gg: {len(gg)}'
            # print(log_str)
            sum_grasp_num += len(gg)
            sum_grasp_width += gg.widths.sum()
            if (batch_idx % 256 == 0
                    and batch_idx > 0) or batch_idx == len(test_data) - 1:
                sum_grasp_width /= sum_grasp_num
                sum_grasp_num /= 256
                logging.info(f'Scene: {batch_idx // 256 + args.scene_l - 1}:')
                logging.info(f'avg grasp num: {sum_grasp_num:.3f}')
                logging.info(f'avg grasp width: {sum_grasp_width:.3f}')
                sum_grasp_num = 0
                sum_grasp_width = 0

            # save grasps
            save_dir = os.path.join(args.dump_dir, SCENE_LIST[batch_idx])
            save_dir = os.path.join(save_dir, camera)
            save_path = os.path.join(save_dir,
                                     str(batch_idx % 256).zfill(4) + '.npy')
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            # if len(gg) > 50:
            #     gg = gg[:50]
            gg.save_npy(save_path)

    # time stat
    batch_idx -= 1
    time_init = time_init / batch_idx * 1000
    time_iter = time_iter / batch_idx * 1000
    time_detect = time_detect / batch_idx * 1000
    time_total = time_init + time_iter + time_detect

    logging.info('Time stats:')
    logging.info(f'Total: {time_total:.3f} ms')
    logging.info(
        f'init: {time_init:.3f} ms  iter: {time_iter:.3f} ms  detect: {time_detect:.3f} ms'
    )


def evaluate(save_folder):
    # res = np.load('temp_result.npy')
    ge = GraspNetEval(root=args.scene_path,
                      camera=camera,
                      split=(args.scene_l, args.scene_r))
    res, ap, colli = ge.eval_scene_lr(args.dump_dir,
                                      args.scene_l,
                                      args.scene_r,
                                      proc=args.num_workers)
    np.save(os.path.join(save_folder, 'temp_result.npy'), res)
    # get ap 0.8 and ap 0.4
    aps = res.mean(0).mean(0).mean(0)
    logging.info(f'Scene: {args.scene_l} ~ {args.scene_r}')
    logging.info(f'colli == {colli}')
    logging.info(f'ap == {ap}')
    logging.info(f'ap0.8 == {aps[3]}')
    logging.info(f'ap0.4 == {aps[1]}')


if __name__ == '__main__':
    # multiprocess
    # mp.set_start_method('spawn')
    # set torch and gpu setting
    np.set_printoptions(precision=4, suppress=True)
    torch.set_printoptions(precision=4, sci_mode=False)
    if torch.cuda.is_available():
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = False
    else:
        raise RuntimeError('CUDA not available')

    # random seed
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    # Set-up output directories
    net_desc = datetime.datetime.now().strftime('%y%m%d_%H%M%S')
    net_desc = net_desc + '_' + args.description
    net_desc = 'graspnet_test' + net_desc

    save_folder = os.path.join(args.logdir, net_desc)
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # Save commandline args
    if args is not None:
        params_path = os.path.join(save_folder, 'commandline_args.json')
        with open(params_path, 'w') as f:
            json.dump(vars(args), f)

    # Initialize logging
    logging.root.handlers = []
    logging.basicConfig(
        level=logging.INFO,
        filename='{0}/{1}.log'.format(save_folder, 'log'),
        format=
        '[%(asctime)s] {%(pathname)s:%(lineno)d} %(levelname)s - %(message)s',
        datefmt='%H:%M:%S')
    # set up logging to console
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG)
    # set a format which is simpler for console use
    formatter = logging.Formatter('%(name)-12s: %(levelname)-8s %(message)s')
    console.setFormatter(formatter)
    # add the handler to the root logger
    logging.getLogger('').addHandler(console)

    inference()
    evaluate(save_folder)
