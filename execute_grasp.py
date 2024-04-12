import argparse
import faulthandler
import os
import random
from datetime import datetime as dt
from time import sleep, time
import cv2
import cupoch
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from GraspToolBox.image_helpers import RealsenseCamera
from GraspToolBox.ord_helpers import (matrix_to_pose, matrix_to_q,
                                      pose_realsense, pose_to_matrix,
                                      q_to_euler, q_to_matrix,
                                      trans_camera_to_hand)
from GraspToolBox.robot_helpers import RobotController
from PIL import Image
from scipy.signal import medfilt2d
from thop import clever_format, profile

from dataset.config import get_camera_intrinsic
from dataset.evaluation import (anchor_output_process, collision_detect,
                                detect_2d_grasp, detect_6d_grasp_multi,
                                get_thetas_widths)
from dataset.pc_dataset_tools import center2dtopc
from dataset.grasp import RectGraspGroup
from models.anchornet import AnchorGraspNet
from models.localgraspnet import PatchMultiGraspNet
from train_utils import *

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

# pc
parser.add_argument('--all-points-num', type=int)
parser.add_argument('--center-num', type=int)
parser.add_argument('--group-num', type=int)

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

# grasp detection
parser.add_argument('--heatmap-thres', type=float, default=0.01)
parser.add_argument('--local-k', type=int, default=10)
parser.add_argument('--local-thres', type=float, default=0.01)
parser.add_argument('--rotation-num', type=int, default=1)

# others
parser.add_argument('--times', type=int, default=100, help='Random seed')
parser.add_argument('--random-seed', type=int, default=123, help='Random seed')

args = parser.parse_args()

eps = 1e-6


def pointcloud_filter(robot: RobotController, points_in_camera):
    # get camera pose
    T_hand_in_base = pose_to_matrix(robot.get_pose())
    T_camera_in_hand = pose_to_matrix(pose_realsense)
    T_camera_in_base = T_hand_in_base @ T_camera_in_hand
    # transform
    points_in_camera = points_in_camera.squeeze()
    xyzs = torch.cat([
        points_in_camera[..., :3],
        torch.ones((len(points_in_camera), 1), device='cuda')
    ], 1)
    points_in_base = torch.mm(
        torch.from_numpy(T_camera_in_base).to(device='cuda',
                                              dtype=torch.float64),
        xyzs.double().T)
    points_in_base = points_in_base.float().T
    # filter points in workspace
    # for i in range(3):
    #     print(points_in_base[:, i].min(), points_in_base[:, i].max())
    mask1 = torch.logical_and(points_in_base[:, 0] > -0.5, points_in_base[:, 0]
                              < 0.5)
    mask2 = torch.logical_and(points_in_base[:, 1] > 0.3, points_in_base[:, 1]
                              < 1.0)
    mask3 = torch.logical_and(points_in_base[:, 2] > 0.01, points_in_base[:, 2]
                              < 1.0)
    mask = torch.logical_and(torch.logical_and(mask1, mask2), mask3)
    filtered_points = points_in_camera[mask][None]
    # vis_filtered_points = points_in_camera[mask].cpu().numpy()[..., :3]
    # filtered_pc = o3d.geometry.PointCloud()
    # filtered_pc.points = o3d.utility.Vector3dVector(vis_filtered_points)
    # o3d.visualization.draw_geometries([filtered_pc])
    return filtered_points


def grasp_filter(robot: RobotController, gg):
    rotations = gg.rotations.copy()
    translations = gg.translations.copy()
    # transform to matrix
    T_grasp_in_camera = np.zeros((len(translations), 4, 4))
    T_grasp_in_camera[:, :3, :3] = rotations
    T_grasp_in_camera[:, :3, 3] = translations
    T_grasp_in_camera[:, 3, 3] = 1
    # get camera pose
    T_hand_in_base = pose_to_matrix(robot.get_pose())
    T_camera_in_hand = pose_to_matrix(pose_realsense)
    T_camera_in_base = T_hand_in_base @ T_camera_in_hand
    T_grasp_in_base = np.einsum('ij,njk->nik', T_camera_in_base,
                                T_grasp_in_camera)
    # filter
    translations = T_grasp_in_base[:, :3, 3]
    rotations = T_grasp_in_base[:, :3, :3]
    mask1 = np.logical_and(translations[:, 0] > -0.3, translations[:, 0] < 0.3)
    mask2 = np.logical_and(translations[:, 1] > 0.3, translations[:, 1] < 0.8)
    mask3 = np.logical_and(translations[:, 2] > 0.03, translations[:, 2] < 1)
    mask = np.logical_and(np.logical_and(mask1, mask2), mask3)
    # make grasp is not that parallel to desk
    mask_parallel = np.logical_and(rotations[:, 2, 0] < 0.5, rotations[:, 1, 0]
                                   > -0.5)
    mask = np.logical_and(mask, mask_parallel)
    print('grasp before filter ==', len(mask))
    print('grasp after filter ==', mask.sum())
    # filter and fix score
    # gg.scores *= 0.5 - 0.5 * rotations[:, 2, 0]
    gg = gg[mask]
    return gg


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


def inference(view_points,
              rgbd,
              x,
              ori_rgb,
              ori_depth,
              use_heatmap=False,
              vis_heatmap=False):
    with torch.no_grad():
        if use_heatmap:
            # 2d prediction
            pred_2d, _ = anchornet(x)

            loc_map, cls_mask, theta_offset, height_offset, width_offset = \
                anchor_output_process(*pred_2d, sigma=args.sigma)

            # detect 2d grasp (x, y, theta)
            rect_gg = detect_2d_grasp(loc_map,
                                      cls_mask,
                                      theta_offset,
                                      height_offset,
                                      width_offset,
                                      ratio=args.ratio,
                                      anchor_k=args.anchor_k,
                                      anchor_w=args.hggd_anchor_w,
                                      anchor_z=args.anchor_z,
                                      mask_thre=args.heatmap_thres,
                                      center_num=args.center_num,
                                      grid_size=args.grid_size,
                                      grasp_nms=args.grid_size,
                                      reduce='max')

            # check 2d result
            if rect_gg.size == 0:
                print('No 2d grasp found')
                return

            # show heatmap
            if vis_heatmap:
                rgb_t = x[0, 1:].cpu().numpy().squeeze().transpose(2, 1, 0)
                resized_rgb = Image.fromarray((rgb_t * 255.0).astype(np.uint8))
                resized_rgb = np.array(
                    resized_rgb.resize((args.input_w, args.input_h))) / 255.0
                depth_t = ori_depth.cpu().numpy().squeeze().T
                plt.subplot(221)
                plt.imshow(rgb_t)
                plt.subplot(222)
                plt.imshow(depth_t)
                plt.subplot(223)
                plt.imshow(loc_map.squeeze().T, cmap='jet')
                plt.subplot(224)
                rect_rgb = rect_gg.plot_rect_grasp_group(resized_rgb, 0)
                plt.imshow(rect_rgb)
                plt.tight_layout()
                plt.show()
        else:
            # ratio = 16
            # init_row = np.linspace(ratio, 360 - ratio, 360 // ratio - 1)[:-1]
            # init_col = np.linspace(ratio, 640 - ratio, 640 // ratio - 1)[:-1]
            # init_interval_row = init_row[1] - init_row[0]
            # init_interval_col = init_col[1] - init_col[0]
            # init_row += init_interval_row // 2
            # init_col += init_interval_col // 2
            # init_center = np.stack(np.meshgrid(init_col, init_row),
            #                        0).T.reshape(-1, 2).astype(np.int64)

            init_center = []
            grid_x = [0, 0, 0, 4, 4, 4, -4, -4, -4]
            grid_y = [0, 4, -4, 0, 4, -4, 0, 4, -4]
            ori_rgb = ori_rgb.squeeze().permute(2, 1, 0).cpu().numpy().astype(
                np.float32)
            ori_rgb = cv2.resize(ori_rgb, (640, 360),
                                 interpolation=cv2.INTER_AREA)

            def on_EVENT_LBUTTONDOWN(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    xy = '%d,%d' % (x, y)
                    init_center.append([x, y])
                    # for i in range(9):
                    #     init_center.append([x + grid_x[i], y + grid_y[i]])
                    cv2.circle(ori_rgb, (x, y), 7, (255, 0, 0), thickness=-1)
                    cv2.putText(ori_rgb,
                                xy, (x, y),
                                cv2.FONT_HERSHEY_PLAIN,
                                1.0, (0, 0, 0),
                                thickness=1)
                    cv2.imshow('image', cv2.cvtColor(ori_rgb,
                                                     cv2.COLOR_RGB2BGR))
                    print(x, y)

            cv2.namedWindow('image', cv2.WINDOW_NORMAL)
            cv2.setMouseCallback('image', on_EVENT_LBUTTONDOWN)
            cv2.imshow('image', cv2.cvtColor(ori_rgb, cv2.COLOR_RGB2BGR))
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            init_center = np.array(init_center)
            print('choice center list: ', init_center)

            rect_gg = RectGraspGroup(centers=init_center,
                                     heights=np.full((len(init_center), ), 25),
                                     depths=np.full((len(init_center), ), 20))

            # if vis_heatmap:
            #     rgb_t = x[0, 1:].cpu().numpy().squeeze().transpose(2, 1, 0)
            #     depth_t = ori_depth.cpu().numpy().squeeze().T
            #     plt.subplot(121)
            #     plt.imshow(rgb_t)
            #     plt.subplot(122)
            #     plt.imshow(depth_t)
            #     plt.show()

        # only need to convert to 3d centers
        valid_local_centers, _ = center2dtopc([rect_gg],
                                              args.center_num,
                                              ori_depth,
                                              (args.input_w, args.input_h),
                                              append_random_center=False,
                                              is_training=False)

        # seg local patches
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
            # fit to different grippers
            if args.norm_space:
                radius *= args.anchor_w / 60.0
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
        local_patches = F.grid_sample(rgbd[None].expand(len(centers_t), -1, -1,
                                                        -1),
                                      grid_idxs,
                                      mode='nearest',
                                      align_corners=False)
        local_patches = local_patches.permute(0, 3, 2, 1).contiguous()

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
        _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
            local_patches)
        theta_cls = theta_cls.sigmoid().clip(
            eps, 1 - eps).detach().cpu().numpy().squeeze()
        theta_offset = theta_offset.clip(-0.5,
                                         0.5).detach().cpu().numpy().squeeze()
        width_reg = width_reg.detach().cpu().numpy().squeeze()

        # get theta
        thetas, widths_6d = get_thetas_widths(theta_cls,
                                              theta_offset,
                                              width_reg,
                                              anchor_w=args.anchor_w,
                                              rotation_num=1)

        # detect 6d grasp from 2d output and 6d output
        pred_grasp, pred_6d_gg = detect_6d_grasp_multi(thetas,
                                                       widths_6d,
                                                       pred,
                                                       offset,
                                                       valid_local_centers,
                                                       anchors,
                                                       alpha=args.alpha *
                                                       args.anchor_w / 60.0,
                                                       k=args.local_k)

        # collision detect
        pred_gg, valid_mask = collision_detect(
            view_points[..., :3].squeeze(),  # batch_size == 1 when valid
            pred_6d_gg,
            mode='graspnet')
        pred_grasp = pred_grasp[valid_mask]
        # pred_gg = pred_6d_gg

        # filter
        pred_gg = grasp_filter(robot, pred_gg)

        # nms
        # mask = (pred_gg.scores > 0.3)
        # pred_gg = pred_gg[mask]
        # pred_gg = pred_gg.nms(0.02 * args.anchor_w / 60, 60 * np.pi / 180)
        pred_gg = pred_gg.nms()
        return pred_gg


def trans_camera_to_base(robot: RobotController, T_pose_in_camera):
    # trans to hand
    T_pose_in_hand = trans_camera_to_hand(T_pose_in_camera)
    # get current trans matrix
    pose = robot.get_pose()
    # transform
    T_hand_in_base = pose_to_matrix(pose)
    T_pose_in_base = T_hand_in_base @ T_pose_in_hand
    return T_pose_in_base


def execute(robot: RobotController, pred_gg):
    T_pose_in_camera = np.zeros((4, 4))
    T_pose_in_camera[:3, :3] = pred_gg.rotations[0]
    T_pose_in_camera[:3, 3] = pred_gg.translations[0]
    T_pose_in_camera[3, 3] = 1

    robot_pose = robot.get_pose()
    print('current pose ==', robot_pose)
    print('grasp pose in camera ==\n', T_pose_in_camera)

    T_pose_in_base = trans_camera_to_base(robot, T_pose_in_camera)
    T_init_grasp_pose = np.zeros((4, 4))
    T_init_grasp_pose[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    T_init_grasp_pose[3, 3] = 1

    T_pose_in_base = T_pose_in_base @ T_init_grasp_pose
    print('T in base ==\n', T_pose_in_base)
    print('grasp pos ==', T_pose_in_base[:3, 3])
    print('euler ==', q_to_euler(matrix_to_q(T_pose_in_base[:3, :3])))

    pos = T_pose_in_base[:3, 3]
    # symmetry
    q = matrix_to_q(T_pose_in_base[:3, :3])
    q_sym = matrix_to_q(
        T_pose_in_base[:3, :3] @ np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]))
    grasp_pose = np.hstack([pos, q])
    grasp_pose_sym = np.hstack([pos, q_sym])
    dis = 1 - np.abs(np.dot(robot_pose[3:], grasp_pose[3:]))
    dis_sym = 1 - np.abs(np.dot(robot_pose[3:], grasp_pose_sym[3:]))
    print(robot_pose[3:], grasp_pose[3:])
    print(dis, dis_sym)
    if dis < dis_sym:
        robot.get_grasp(grasp_pose, force=80, need_confirm=False)
    else:
        robot.get_grasp(grasp_pose_sym, force=80, need_confirm=False)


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
    anchornet = AnchorGraspNet(in_dim=4,
                               ratio=args.ratio,
                               anchor_k=args.anchor_k)
    localnet = PatchMultiGraspNet(args.anchor_num**2,
                                  theta_k_cls=6,
                                  feat_dim=args.embed_dim,
                                  anchor_w=args.anchor_w,
                                  mode=args.mode,
                                  model_type=args.model_type,
                                  xyz_mode=args.xyz_mode,
                                  use_info=args.use_info)
    x = torch.randn((48, 64, 64, 6), device='cuda')
    macs, params = clever_format(profile(localnet.cuda(), inputs=(x, )), '%.3f')
    logging.info(f'macs == {macs}  params == {params}')

    # gpu
    anchornet = anchornet.cuda()
    localnet = localnet.cuda()

    # Load checkpoint
    check_point = torch.load(args.checkpoint_path)
    anchornet.load_state_dict(check_point['anchor'])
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
    anchornet.eval()
    localnet.eval()

    # set up camera and robot
    robot = RobotController(a=0.8, v=0.8, planner='RRT')
    camera = RealsenseCamera()
    # set up visualizer
    # vis = o3d.visualization.Visualizer()
    # vis.create_window()
    test_ind = 0
    try:
        while True:
            robot.move_home()
            # robot.move_newhome()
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
                                  (args.input_w, args.input_h))[0]
            depth = depth / 1000.0
            depth = torch.clip((depth - depth.mean()), -1, 1)
            # generate 2d input
            x = torch.concat([depth[None], rgb], 1)
            x = x.to(device='cuda', dtype=torch.float32)

            # inference
            pred_gg = inference(view_points,
                                rgbd,
                                x,
                                ori_rgb,
                                ori_depth,
                                use_heatmap=True,
                                vis_heatmap=False)

            # get grasp vs
            grasp_geo = pred_gg.to_open3d_geometry_list()
            cloud = view_points[..., :3].cpu().numpy().squeeze()
            rgb = view_points[..., 3:6].cpu().numpy().squeeze()
            vispc = o3d.geometry.PointCloud()
            vispc.points = o3d.utility.Vector3dVector(cloud)
            vispc.colors = o3d.utility.Vector3dVector(rgb)
            top_grasp = pred_gg[0:1].to_open3d_geometry_list(scale=4.0)
            grasp_geo = pred_gg[1:].to_open3d_geometry_list()
            o3d.visualization.draw_geometries([vispc] + top_grasp + grasp_geo)
            # update open3d visualizer
            # vis.clear_geometries()
            # vis.add_geometry(vispc)
            # vis.add_geometry(top_grasp[0])
            # for g in grasp_geo:
            #     vis.add_geometry(g)
            # ctr = vis.get_view_control()
            # ctr.rotate(0, 925)
            # ctr.set_zoom(0.4)
            # vis.update_renderer()
            # vis.poll_events()

            if len(pred_gg) == 0:
                print('No grasp found!')
            else:
                keyboard_input = input('execute? y/n: ')
                if keyboard_input == 'y':
                    execute(robot, pred_gg)
                else:
                    keyboard_input = input('continue? y/n: ')
                    if keyboard_input != 'y':
                        break

    except KeyboardInterrupt:
        vis.destroy_window()
