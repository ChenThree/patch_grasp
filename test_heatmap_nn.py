# Test script for Point-NN based grasp network
# Based on test_graspnet_heatmap.py with PointNNMultiGraspNet as local grasp network

import argparse
import os
import random
from time import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur
from torch.utils.data import DataLoader

import open3d as o3d
from tqdm import tqdm
from thop import clever_format, profile

from customgraspnetAPI import Grasp as GraspNetGrasp
from customgraspnetAPI import GraspGroup as GraspNetGraspGroup
from customgraspnetAPI import GraspNetEval
from dataset.config import camera, get_camera_intrinsic
from dataset.evaluation import (anchor_output_process, collision_detect,
                                sample_2d_centers, detect_6d_grasp_multi,
                                get_thetas_widths)
from dataset.grasp import GraspGroup as OurGraspGroup
from dataset.grasp import RectGraspGroup as OurRectGraspGroup
from dataset.graspnet_dataset import GraspnetPointDataset
from dataset.pc_dataset_tools import (center2dtopc, data_process,
                                      get_local_patches)
from models.anchornet import AnchorGraspNet
from models.localgraspnet_nn import PointNNMultiGraspNet
from train_utils import *

parser = argparse.ArgumentParser()
parser.add_argument('--heatmap-checkpoint-path', default=None)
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

# hggd
parser.add_argument('--feature-dim',
                    type=int,
                    default=128,
                    help='Feature dim for anchornet')
parser.add_argument('--input-h', type=int, default=360)
parser.add_argument('--input-w', type=int, default=640)
parser.add_argument('--sigma', type=int, default=10)
parser.add_argument('--ratio', type=int, default=8)
parser.add_argument('--anchor-k', type=int, default=6)
parser.add_argument('--anchor-w-hggd', type=float, default=0.06)
parser.add_argument('--anchor-z', type=float, default=20.0)
parser.add_argument('--min-dis', type=float, default=0.01)
parser.add_argument('--grid-size', type=float, default=0.01)
parser.add_argument('--loc-a', type=float, default=1)
parser.add_argument('--reg-b', type=float, default=5)
parser.add_argument('--cls-c', type=float, default=1)

# net
parser.add_argument('--embed-dim', type=int, default=256)
parser.add_argument('--use-fullpc', action='store_true')
parser.add_argument('--use-patchpc', action='store_true')
parser.add_argument('--anchor-w', type=float, default=100.0)
parser.add_argument('--anchor-num', type=int, default=7)

# Point-NN specific
parser.add_argument('--memory-bank-size', type=int, default=50000)
parser.add_argument('--top-k-prototypes', type=int, default=50)
parser.add_argument('--prototype-temp', type=float, default=0.1)
parser.add_argument('--use-prototype', action='store_true',
                    help='Use prototype-based soft regression during inference')

# patch
parser.add_argument('--patch-only',
                    action='store_true',
                    help='whether use only local patches to train')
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
parser.add_argument('--center-num', type=int, default=100)
parser.add_argument('--group-num', type=int, default=512)
parser.add_argument('--local-grasp-num', type=int, default=1000)

# grasp detection
parser.add_argument('--collision-detect',
                    action='store_true',
                    help='whether use collision detection')
parser.add_argument('--heatmap-thres', type=float, default=0.01)
parser.add_argument('--local-k', type=int, default=10)
parser.add_argument('--local-thres', type=float, default=0.01)
parser.add_argument('--rotation-num', type=int, default=1)

# evaluate
parser.add_argument(
    '--multi-scale',
    action='store_true',
    help=
    'whether to conduct evaluation on different sizes as scaled-balanced grasp')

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

# camera-invariant args
# assume z == 0.4 m
z = 0.4
fx = get_camera_intrinsic()[0, 0]
scale_x = 1280 // args.input_w
args.anchor_w_hggd = np.ceil(args.anchor_w_hggd * fx / z / scale_x)
args.grid_size = np.ceil(args.grid_size * fx / z / scale_x)
args.min_dis = np.ceil(args.min_dis * fx / z / scale_x)
# adjust to mask, w % 5 == 0, grid_size is int
args.grid_size = int(args.grid_size)
args.min_dis = int(args.min_dis)
args.anchor_w_hggd = (args.anchor_w_hggd // 5 + 1) * 5
print(args.grid_size, args.min_dis, args.anchor_w_hggd)

eps = 1e-6


def inference():
    sceneIds = list(range(args.scene_l, args.scene_r))
    # Create Dataset and Dataloader
    test_dataset = GraspnetPointDataset(args.all_points_num,
                                        camera,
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
    input_channels = 4
    anchornet = AnchorGraspNet(in_dim=input_channels,
                               ratio=args.ratio,
                               anchor_k=args.anchor_k,
                               feature_dim=args.feature_dim)

    # Create Point-NN based grasp network
    localnet = PointNNMultiGraspNet(
        k_cls=args.anchor_num**2,
        in_dim=6,
        points=args.group_num,
        theta_k_cls=6,
        embed_dim=args.embed_dim,
        anchor_w=args.anchor_w,
        dropout_p=0.2,
        use_info=False,  # Keep it simple for testing
        k_neighbors=16,
        memory_bank_size=args.memory_bank_size,
        top_k_prototypes=args.top_k_prototypes,
        temperature=args.prototype_temp)

    localnet_params = sum(p.numel() for p in localnet.parameters())
    logging.info(f'localnet paras == {localnet_params}')

    # cuda
    anchornet = anchornet.cuda()
    localnet = localnet.cuda()

    # Load checkpoint
    heatmap_check_point = torch.load(args.heatmap_checkpoint_path)
    check_point = torch.load(args.checkpoint_path)
    anchornet.load_state_dict(heatmap_check_point['anchor'])
    localnet.load_state_dict(check_point['local'], strict=False)

    # Load memory bank if available
    if 'memory_bank' in check_point and os.path.exists(check_point['memory_bank']):
        localnet.load_memory_bank(check_point['memory_bank'])
        logging.info(f'-> loaded memory bank from {check_point["memory_bank"]}')

    # load checkpoint
    basic_ranges = torch.linspace(-1, 1, args.anchor_num + 1).cuda()
    basic_anchors = (basic_ranges[1:] + basic_ranges[:-1]) / 2
    anchors = {'gamma': basic_anchors, 'beta': basic_anchors}
    anchors['gamma'] = check_point['gamma']
    anchors['beta'] = check_point['beta']
    logging.info('Using saved anchors')
    logging.info('-> loaded heatmap checkpoint %s ' %
                 (args.heatmap_checkpoint_path))
    logging.info('-> loaded localgrasp checkpoint %s ' % (args.checkpoint_path))
    logging.info(f'-> use_prototype: {args.use_prototype}')
    logging.info(f'-> memory bank size: {localnet.memory_bank.size}')
    # network eval mode
    anchornet.eval()
    localnet.eval()

    time_2d, time_data, time_6d, time_colli, time_nms = 0, 0, 0, 0, 0
    anchor_ws = np.array([60])
    batch_idx = -1
    sum_grasp_num = 0
    sum_grasp_width = 0
    with torch.no_grad():
        for anchor_data, rgb, depth, grasppaths, gtdepth, fullpcs, cameras in tqdm(
                test_data, desc='test', ncols=80):
            batch_idx += 1
            rgb, depth, gtdepth = rgb.cuda(), depth.cuda(), gtdepth.cuda()
            # get scene points
            view_points, masks, idxs = test_data.dataset.helper.to_scene_points(
                rgb, depth, include_rgb=True)
            points = view_points[..., :3]
            view_points = view_points.squeeze()
            gtpcs, masks, idxs = test_data.dataset.helper.to_scene_points(
                rgb, gtdepth, include_rgb=False)
            # get xyz maps
            xyzs = test_data.dataset.helper.to_xyz_maps(depth)
            gtxyzs = test_data.dataset.helper.to_xyz_maps(gtdepth)
            if args.use_fullpc:
                rgbd = torch.cat([rgb.squeeze(), gtxyzs.squeeze()], 0)
            else:
                rgbd = torch.cat([rgb.squeeze(), xyzs.squeeze()], 0)

            # get time
            torch.cuda.synchronize()
            start = time()

            # 2d prediction
            x, _, _, _, _ = anchor_data
            x = x.to(device='cuda', dtype=torch.float32)
            pred_2d, _ = anchornet(x)
            # sample 2d grasp centers
            loc_map = anchor_output_process(*pred_2d, sigma=args.sigma)[0]
            rect_gg = sample_2d_centers(loc_map, args.grid_size,
                                        args.center_num, args.grid_size)

            # get 2d time
            if batch_idx > 0:
                torch.cuda.synchronize()
                time_2d += time() - start
                start = time()

            # check 2d result
            if rect_gg.size == 0:
                print('No 2d grasp found')
                continue

            # seg local pcs
            total_gg = GraspNetGraspGroup()
            # iteration different scale of width and offset
            for anchor_w in anchor_ws:
                # get patch
                if args.patch_only or args.use_patchpc:
                    rect_gg.depths = np.zeros(rect_gg.size)
                    # only need to convert to 3d centers
                    valid_local_centers, _ = center2dtopc(
                        [rect_gg],
                        args.center_num,
                        depth, (args.input_w, args.input_h),
                        append_random_center=False,
                        is_training=False)
                # get local pc
                else:
                    rect_gg.depths = np.zeros(rect_gg.size)
                    random_grasp_widths = anchor_w * np.ones(rect_gg.size)
                    rect_ggs = [rect_gg]
                    pc_group, valid_local_centers, _, _, _, _ = data_process(
                        gtpcs if args.use_fullpc else points,
                        depth,
                        rect_ggs,
                        args.center_num,
                        args.group_num, (args.input_w, args.input_h),
                        grasp_widths=random_grasp_widths,
                        min_points=32,
                        is_training=False)

                    rect_gg = rect_ggs[0]

                # get data time
                if batch_idx > 0:
                    torch.cuda.synchronize()
                    time_data += time() - start
                    start = time()

                # seg local patches
                if args.patch_only or args.use_patchpc:
                    # using grid sample to downsample and get patches
                    _, w, h = rgbd.shape
                    # construct standard grid
                    x = torch.linspace(0,
                                       1,
                                       args.patch_size,
                                       device='cuda',
                                       dtype=torch.float32)
                    grid_x, grid_y = torch.meshgrid(x, x)
                    grid_idxs = torch.stack([grid_x, grid_y],
                                            -1) - 0.5  # centering
                    # move to corresponding centers
                    ratio = w / args.input_w
                    centers_t = ratio * torch.from_numpy(
                        rect_gg.centers).cuda()  # N, 2
                    # calculate grid pos in original image
                    grid_idxs = grid_idxs[None].expand(len(centers_t), -1, -1,
                                                       -1)
                    if args.adaptive_patch:
                        # adaptive radius
                        intrinsics = get_camera_intrinsic(camera)
                        fx = intrinsics[0, 0]
                        radius = torch.full((len(centers_t), ),
                                            0.10,
                                            device='cuda')
                        radius *= anchor_w / args.anchor_w
                        radius *= 2 * fx / valid_local_centers[
                            0][:, 2]  # in ori image
                        grid_idxs = grid_idxs * radius[:, None, None,
                                                       None]
                    else:
                        grid_idxs = grid_idxs * args.patch_size * ratio
                    # move to coresponding centers
                    grid_idxs = grid_idxs + torch.flip(
                        centers_t[:, None, None], [-1])
                    # normalize to [-1, 1]
                    grid_idxs = grid_idxs / torch.FloatTensor([(h - 1), (w - 1)
                                                               ]).cuda() * 2 - 1
                    local_patches = F.grid_sample(rgbd[None].expand(
                        len(centers_t), -1, -1, -1),
                                                  grid_idxs,
                                                  mode='nearest',
                                                  align_corners=False)
                    local_patches = local_patches.permute(0, 3, 2,
                                                          1).contiguous()
                else:
                    local_patches = None

                # norm space
                if args.norm_space and local_patches is not None:
                    # move to (0, 0, 0)
                    mask = (local_patches[..., -1:] > 0)
                    patch_centers = valid_local_centers[0][:, None, None]
                    patch_centers = patch_centers.expand(
                        -1, args.patch_size, args.patch_size, -1)
                    local_patches[..., 3:] -= mask * patch_centers
                    # grid size in real = 2 * augmented_width
                    # grid size in pixel = 2 * fx * augmented_width / center_depth
                    local_patches[..., 3:] /= anchor_w / 1e3

                # get gamma and beta classification result using Point-NN
                if args.patch_only:
                    # Use patch points as input [B, N, 6]
                    input_points = local_patches.view(len(local_patches), -1,
                                                      6).contiguous()
                    _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                        input_points, use_prototype=args.use_prototype)
                else:
                    if args.use_patchpc:
                        input_points = local_patches.view(len(local_patches), -1,
                                                          6).contiguous()
                    else:
                        input_points = pc_group
                    _, pred, offset, theta_cls, theta_offset, width_reg = localnet(
                        input_points, use_prototype=args.use_prototype)

                theta_cls = theta_cls.sigmoid().clip(
                    eps, 1 - eps).detach().cpu().numpy().squeeze()
                theta_offset = theta_offset.clip(
                    -0.5, 0.5).detach().cpu().numpy().squeeze()
                width_reg = width_reg.detach().cpu().numpy().squeeze()

                # get theta
                thetas, widths_6d = get_thetas_widths(theta_cls,
                                                      theta_offset,
                                                      width_reg,
                                                      anchor_w=anchor_w,
                                                      rotation_num=1)

                # detect 6d grasp from 2d output and 6d output
                pred_grasp, pred_6d_gg = detect_6d_grasp_multi(
                    camera,
                    thetas,
                    widths_6d,
                    pred,
                    offset,
                    valid_local_centers,
                    anchors,
                    alpha=args.alpha * anchor_w / args.anchor_w,
                    k=args.local_k)

                # get 6d time
                if batch_idx > 0:
                    time_6d += time() - start
                    start = time()

                # collision detect
                if args.collision_detect:
                    pred_gg, valid_mask = collision_detect(
                        points.squeeze(),
                        pred_6d_gg,
                        mode='graspnet')
                    pred_grasp = pred_grasp[valid_mask]
                else:
                    pred_gg = pred_6d_gg

                # get collision detect
                if batch_idx > 0:
                    time_colli += time() - start
                    start = time()

                # Dump results for evaluation
                gg = GraspNetGraspGroup(np.zeros((len(pred_gg), 17)))
                gg.scores = pred_gg.scores
                gg.widths = pred_gg.widths
                gg.heights = pred_gg.heights / args.alpha * 0.02
                gg.depths = pred_gg.depths / args.alpha * 0.02
                gg.rotation_matrices = pred_gg.rotations
                gg.translations = pred_gg.translations
                gg.object_ids = np.full((len(pred_gg), ), -1)
                total_gg.add(gg)

            if batch_idx > 0:
                torch.cuda.synchronize()
                time_nms += time() - start

            sum_grasp_num += len(total_gg)
            sum_grasp_width += total_gg.widths.sum()
            if batch_idx % 256 == 255:
                sum_grasp_width /= sum_grasp_num
                sum_grasp_num /= 256
                if batch_idx == len(test_data) - 1:
                    logging.info(f'Scene: {args.scene_r - 1}:')
                else:
                    logging.info(f'Scene: {batch_idx // 256 + args.scene_l}:')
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
            total_gg.save_npy(save_path)

    # time stat
    batch_idx -= 1
    time_2d = time_2d / batch_idx * 1000
    time_data = time_data / batch_idx * 1000
    time_6d = time_6d / batch_idx * 1000
    time_colli = time_colli / batch_idx * 1000
    time_nms = time_nms / batch_idx * 1000
    logging.info('Time stats:')
    logging.info(
        f'Total: {time_2d + time_data + time_6d + time_colli + time_nms:.3f} ms'
    )
    logging.info(
        f'2d: {time_2d:.3f} ms  data: {time_data:.3f} ms  6d: {time_6d:.3f} ms  colli: {time_colli:.3f} ms  nms: {time_nms:.3f} ms'
    )


def evaluate(save_folder, multi_scale=False):
    ge = GraspNetEval(root=args.scene_path,
                      camera=camera,
                      split=(args.scene_l, args.scene_r))
    if multi_scale:
        # eval different scales
        for scale in ['small', 'medium', 'large']:
            logging.info(f'Current evaluating scale: {scale}')
            res, ap, colli = ge.eval_scene_lr(args.dump_dir,
                                              args.scene_l,
                                              args.scene_r,
                                              scale=scale,
                                              proc=args.num_workers)
            np.save(os.path.join(save_folder, f'temp_result_{scale}.npy'), res)
            # get ap 0.8 and ap 0.4
            aps = res.mean(0).mean(0).mean(0)
            logging.info(f'colli == {colli}')
            logging.info(f'ap == {ap}  ap0.8 == {aps[3]}  ap0.4 == {aps[1]}')
        # eval all scale
        res, ap, colli = ge.eval_scene_lr(args.dump_dir,
                                          args.scene_l,
                                          args.scene_r,
                                          proc=args.num_workers)
        np.save(os.path.join(save_folder, f'temp_result.npy'), res)
        # get ap 0.8 and ap 0.4
        aps = res.mean(0).mean(0).mean(0)
        logging.info(f'Scene: {args.scene_l} ~ {args.scene_r}')
        logging.info(f'colli == {colli}')
        logging.info(f'ap == {ap}  ap0.8 == {aps[3]}  ap0.4 == {aps[1]}')
    else:
        res, ap, colli = ge.eval_scene_lr(args.dump_dir,
                                          args.scene_l,
                                          args.scene_r,
                                          proc=args.num_workers)
        np.save(os.path.join(save_folder, 'temp_result.npy'), res)
        aps = res.mean(0).mean(0).mean(0)
        logging.info(f'Scene: {args.scene_l} ~ {args.scene_r}')
        logging.info(f'colli == {colli}')
        logging.info(f'ap == {ap}  ap0.8 == {aps[3]}  ap0.4 == {aps[1]}')


if __name__ == '__main__':
    # prepare logger
    net_desc = datetime.datetime.now().strftime('%y%m%d_%H%M%S')
    net_desc = net_desc + '_test_nn_' + args.description
    save_folder = os.path.join(args.logdir, net_desc)
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    logging.root.handlers = []
    logging.basicConfig(
        level=logging.INFO,
        filename='{0}/{1}.log'.format(save_folder, 'log'),
        format='[%(asctime)s] {%(pathname)s:%(lineno)d} %(levelname)s - %(message)s',
        datefmt='%H:%M:%S')
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(name)-12s: %(levelname)-8s %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)

    # Save commandline args
    params_path = os.path.join(save_folder, 'commandline_args.json')
    with open(params_path, 'w') as f:
        json.dump(vars(args), f)

    inference()
    evaluate(save_folder, args.multi_scale)
