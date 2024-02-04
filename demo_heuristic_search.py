import argparse
import os
import random
from time import sleep, time

import matplotlib

matplotlib.use('TkAgg')
import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader
from tqdm import tqdm
from thop import clever_format, profile

from customgraspnetAPI import GraspGroup as GraspNetGraspGroup
from dataset.config import camera, get_camera_intrinsic
from dataset.evaluation import (collision_detect, detect_6d_grasp_multi,
                                get_thetas_widths)
from dataset.grasp import Grasp
from dataset.grasp import GraspGroup as OurGraspGroup
from dataset.grasp import RectGraspGroup
from dataset.pc_dataset_tools import data_process, select_2d_center, center2dtopc
from heuristic_search import (get_init_2d_center, get_refined_2d_center,
                              refined_center_nms)
from models.localgraspnet import PointMultiGraspNet, PatchMultiGraspNet
from train_utils import *

from GraspToolBox.image_helpers import RealsenseCamera

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint-path', default=None)

# image input
parser.add_argument('--rgb-path')
parser.add_argument('--depth-path')

# 2d
parser.add_argument('--input-h', type=int)
parser.add_argument('--input-w', type=int)
parser.add_argument('--sigma', type=int, default=10)
parser.add_argument('--ratio', type=int, default=8)
parser.add_argument('--anchor-k', type=int, default=6)
parser.add_argument('--hggd-anchor-w', type=float, default=75.0)
parser.add_argument('--anchor-z', type=float, default=20.0)
parser.add_argument('--grid-size', type=int, default=12)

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


class PointCloudHelper:

    def __init__(self, all_points_num) -> None:
        # precalculate x,y map
        self.all_points_num = all_points_num
        # get intrinsics
        intrinsics = get_camera_intrinsic()
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        # cal x, y
        ymap, xmap = np.meshgrid(np.arange(720), np.arange(1280))
        points_x = (xmap - cx) / fx
        points_y = (ymap - cy) / fy
        self.points_x = torch.from_numpy(points_x).float()
        self.points_y = torch.from_numpy(points_y).float()

    def to_scene_points(self,
                        rgbs: torch.Tensor,
                        depths: torch.Tensor,
                        include_rgb=True):
        batch_size = rgbs.shape[0]
        feature_len = 3 + 3 * include_rgb
        points_all = -torch.ones((batch_size, self.all_points_num, feature_len),
                                 dtype=torch.float32).cuda()
        # cal z
        idxs = []
        masks = (depths > 0)
        cur_zs = depths / 1000.0
        cur_xs = self.points_x.cuda() * cur_zs
        cur_ys = self.points_y.cuda() * cur_zs
        for i in range(batch_size):
            # convert point cloud to xyz maps
            points = torch.stack([cur_xs[i], cur_ys[i], cur_zs[i]], axis=-1)
            # remove zero depth
            mask = masks[i]
            points = points[mask]
            colors = rgbs[i][:, mask].T

            # random sample if points more than required
            if len(points) >= self.all_points_num:
                cur_idxs = random.sample(range(len(points)),
                                         self.all_points_num)
                points = points[cur_idxs]
                colors = colors[cur_idxs]
                # save idxs for concat fusion
                idxs.append(cur_idxs)

            # concat rgb and features after translation
            if include_rgb:
                points_all[i] = torch.concat([points, colors], axis=1)
            else:
                points_all[i] = points
        return points_all, idxs, masks

    def to_xyz_maps(self, depths):
        # convert xyzs
        cur_zs = depths / 1000.0
        cur_xs = self.points_x.cuda() * cur_zs
        cur_ys = self.points_y.cuda() * cur_zs
        xyzs = torch.stack([cur_xs, cur_ys, cur_zs], axis=-1)
        return xyzs.permute(0, 3, 1, 2)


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
            local_patches = local_patches.permute(0, 3, 2, 1).contiguous()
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
            # move to (0, 0, 0)
            mask = (local_patches[..., -1:] > 0)
            patch_centers = valid_local_centers[0][:, None, None]
            patch_centers = patch_centers.expand(-1, args.patch_size,
                                                 args.patch_size, -1)
            local_patches[..., 3:] -= mask * patch_centers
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
    if upsize != 1:
        new_size = (refine_heatmap.shape[1] * upsize,
                    refine_heatmap.shape[0] * upsize)
        refine_heatmap_upsize = cv2.resize(refine_heatmap, new_size,
                                           cv2.INTER_LINEAR)
    else:
        refine_heatmap_upsize = refine_heatmap
    return refine_heatmap_upsize, refine_heatmap, (valid_local_centers, pred,
                                                   offset, theta_cls,
                                                   theta_offset, width_reg)


def mask_centers(centers, mask):
    center_mask = mask[centers[:, 0], centers[:, 1]] > 0
    return centers[center_mask], center_mask


if __name__ == '__main__':
    # set up pc transform helper
    pc_helper = PointCloudHelper(all_points_num=args.all_points_num)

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

    # Init the model
    localnet = PatchMultiGraspNet(args.anchor_num**2,
                                  mode=args.mode,
                                  theta_k_cls=6,
                                  feat_dim=args.embed_dim,
                                  anchor_w=args.anchor_w,
                                  use_info=True)
    x = torch.randn((48, 64, 64, 6), device='cuda')
    macs, params = clever_format(profile(localnet.cuda(), inputs=(x, )), '%.3f')
    logging.info(f'macs == {macs}  params == {params}')

    # gpu
    localnet = localnet.cuda()

    # Load checkpoint
    check_point = torch.load(args.checkpoint_path)
    localnet.load_state_dict(check_point['local'])
    # load checkpoint
    basic_ranges = torch.linspace(-1, 1, args.anchor_num + 1).cuda()
    basic_anchors = (basic_ranges[1:] + basic_ranges[:-1]) / 2
    anchors = {'gamma': basic_anchors, 'beta': basic_anchors}
    anchors['gamma'] = check_point['gamma']
    anchors['beta'] = check_point['beta']
    logging.info('Using saved anchors')
    print('-> loaded checkpoint %s ' % (args.checkpoint_path))

    # network eval mode
    localnet.eval()

    last_depth = None
    obj_mask = np.ones((640, 360))
    obj_mask[:40] = 0
    obj_mask[600:] = 0
    obj_mask[:, :90] = 0
    obj_mask[:, 230:] = 0
    last_rgb = None
    camera = RealsenseCamera()
    plt.ion()
    ax1 = None
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    with torch.no_grad():
        for i in range(args.stages):
            start = time()
            # read image and convert to tensor
            # ori_depth = np.array(Image.open(args.depth_path))
            # ori_rgb = np.array(Image.open(args.rgb_path)) / 255.0
            ori_rgb, ori_depth = camera.get_image()
            ori_depth = ori_depth.astype(np.float32)
            ori_depth = np.clip(ori_depth, 0, 1000)
            ori_rgb = torch.from_numpy(ori_rgb).permute(2, 1, 0)[None]
            ori_rgb = ori_rgb.to(device='cuda', dtype=torch.float32)
            ori_depth = torch.from_numpy(ori_depth).T[None]
            ori_depth = ori_depth.to(device='cuda', dtype=torch.float32)

            # get scene points
            view_points, masks, idxs = pc_helper.to_scene_points(
                ori_rgb, ori_depth, include_rgb=True)
            points = view_points[..., :3]
            view_points = view_points.squeeze()
            # get xyz maps
            xyzs = pc_helper.to_xyz_maps(ori_depth)
            rgbd = torch.cat([ori_rgb.squeeze(), xyzs.squeeze()], 0)

            # pre-process
            rgb = F.interpolate(ori_rgb, (args.input_w, args.input_h))
            depth = F.interpolate(ori_depth[None],
                                  (args.input_w, args.input_h))[0] / 1000.0

            # set up initial centers
            ratio = args.init_ratio
            workspace = [0, 0, 360, 640]
            init_row_num = 360 // ratio
            init_col_num = 640 // ratio
            centers, init_interval = get_init_2d_center(init_row_num,
                                                        init_col_num, workspace)
            if last_depth is None:
                # object mask
                mask = (obj_mask > 0)
                heatmaps = []
                cur_heatmap = np.zeros((init_row_num, init_col_num))
            else:
                # mask using optical flow
                # print(mask.shape)
                # print(((depth - last_depth) ** 2).sum(0).sum(0).median())
                # mask = ((depth - last_depth) ** 2).sum(0).sum(0) > 0.2
                # mask = np.logical_and(mask.cpu().numpy(), obj_mask > 0)
                # kernel = np.ones((8, 8), np.uint8)
                # mask = (cv2.dilate(mask.astype(np.float32), kernel) > 0)
                prev = last_rgb.cpu().numpy().squeeze().astype(
                    np.float32).mean(0) * 255
                cur = rgb.cpu().numpy().squeeze().astype(
                    np.float32).mean(0) * 255
                flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15,
                                                    3, 5, 1.2, 0)
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                mask = np.logical_and(mag > 4.0, obj_mask > 0)
                # hsv = np.zeros_like(cur)
                # hsv[..., 1] = 255
                # hsv[..., 0] = ang * 180 / np.pi / 2
                # hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
                # bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                # cv2.imshow('optical flow', bgr)
                # cv2.waitKey(0)
                # cv2.destroyAllWindows()

            # mask valid centers
            print('total centers ==', len(centers))
            centers, center_mask = mask_centers(centers, mask)
            print('masked centers ==', len(centers))
            if len(centers) <= 1:
                sleep(0.1)
                continue
            idx_centers = np.arange(init_row_num * init_col_num)[center_mask]
            # search one time
            zoom_factor = 1
            upsize = 1
            _, cur_heatmap, output = heuristic_search(args,
                                                      localnet,
                                                      rgbd,
                                                      points,
                                                      ori_depth,
                                                      upsize,
                                                      cur_heatmap,
                                                      centers,
                                                      idx_centers,
                                                      zoom_factor=zoom_factor)

            # update grasp raw paras
            preds = output[1]
            offsets = output[2]
            theta_clss = output[3]
            theta_offsets = output[4]
            width_regs = output[5]
            valid_local_centers = output[0][0]

            if ax1 is None:
                plt.ion()
                plt.figure()
                ax1 = plt.imshow(mask.T)
                plt.show()
                plt.figure()
                ax2 = plt.imshow(cur_heatmap, cmap='jet')
                plt.show()
                plt.figure()
                ax3 = plt.imshow(rgb.cpu().numpy().squeeze().astype(
                    np.float32).transpose(2, 1, 0))
                plt.show()
            else:
                ax1.set_data(mask.T)
                ax2.set_data(cur_heatmap)
                ax3.set_data(rgb.cpu().numpy().squeeze().astype(
                    np.float32).transpose(2, 1, 0))
            plt.draw()
            plt.pause(1e-3)

            last_depth = depth.clone()
            last_rgb = rgb.clone()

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

            gg = gg.nms(0.02, 30 / 180 * np.pi)
            gg = gg.sort_by_score()[:50]

            pred_gg = OurGraspGroup(translations=gg.translations,
                                    rotations=gg.rotation_matrices,
                                    heights=gg.heights,
                                    widths=gg.widths,
                                    depths=gg.depths,
                                    scores=gg.scores,
                                    object_ids=gg.object_ids)

            # vis grasps
            print('cal ==', (time() - start) * 1e3)
            start = time()
            print('pred gg ==', len(pred_gg))
            grasp_geo = pred_gg.to_open3d_geometry_list()
            cloud = view_points[:, :3].cpu().numpy()
            rgb = view_points[:, 3:6].cpu().numpy()
            vispc = o3d.geometry.PointCloud()
            vispc.points = o3d.utility.Vector3dVector(cloud)
            vispc.colors = o3d.utility.Vector3dVector(rgb)
            # update open3d visualizer
            vis.clear_geometries()
            vis.add_geometry(vispc)
            for g in grasp_geo:
                vis.add_geometry(g)
            ctr = vis.get_view_control()
            ctr.rotate(0, 925)
            ctr.set_zoom(0.4)
            vis.update_renderer()
            vis.poll_events()
            print('render ==', (time() - start) * 1e3)

            # center_meshes = []
            # for center in valid_local_centers[64:80]:
            #     center = center.cpu().numpy()
            #     center_mesh = o3d.geometry.TriangleMesh.create_sphere(
            #         0.007, 20)
            #     center_mesh = center_mesh.translate(center, relative=False)
            #     center_mesh = center_mesh.paint_uniform_color([1, 0, 0])
            #     center_meshes.append(center_mesh)
            # # recovered_pc_group = pc_group[..., :3] + valid_local_centers[0][:, None]
            # recovered_pc_group = valid_local_centers[0][:, None]
            # center_pc = recovered_pc_group.reshape((-1, 3))
            # center_pc = torch.unique(center_pc, dim=0)
            # center_vispc = o3d.geometry.PointCloud()
            # center_vispc.points = o3d.utility.Vector3dVector(
            #     center_pc.cpu().numpy())
            # center_vispc.paint_uniform_color([0, 0, 1])

            # o3d.visualization.draw_geometries([
            #     vispc,
            # ])

    vis.destroy_window()
