import argparse
import itertools
import os
import random
from time import time

import cupoch
import cv2
import numpy as np
import open3d as o3d
import torch
from models.anchornet import AnchorGraspNet
from models.localgraspnet import PointMultiGraspNet, PointMultiGraspNetNew
from models.losses import compute_multicls_loss
from PIL import Image
from scipy.signal import medfilt2d
from torch.utils.data import DataLoader
from torch.utils.dlpack import from_dlpack, to_dlpack
from tqdm import tqdm
from z_2d_heuristic_search import get_init_2d_center, get_refined_2d_center

from customgraspnetAPI import Grasp as GraspNetGrasp
from customgraspnetAPI import GraspGroup as GraspNetGraspGroup
from customgraspnetAPI import GraspNet, GraspNetEval
from dataset.config import camera
from dataset.evaluation import (anchor_output_process, calculate_6d_match,
                                calculate_coverage, calculate_iou_match,
                                collision_detect, detect_2d_grasp,
                                detect_6d_grasp_multi, get_thetas_widths)
from dataset.grasp import Grasp
from dataset.grasp import GraspGroup as OurGraspGroup
from dataset.grasp import RectGraspGroup
from dataset.graspnet_dataset import GraspnetPointDataset
from dataset.pc_dataset_tools import (concat_feature_fusion, data_process,
                                      feature_fusion, get_center_group_label,
                                      get_ori_grasp_label)
from train_utils import *

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint-path-1', default=None)
parser.add_argument('--checkpoint-path-2', default=None)

# dataset
parser.add_argument('--dataset-path')
parser.add_argument('--scene-path')
parser.add_argument('--scene-l', type=int)
parser.add_argument('--scene-r', type=int)
parser.add_argument('--grasp-count', type=int, default=1000)
parser.add_argument('--dump-dir',
                    help='Dump dir to save outputs',
                    default='./pred/test')
parser.add_argument('--num-workers', type=int, default=4)
parser.add_argument('--full-pc-path',
                    type=str,
                    default='/data1/robotics/graspnet_fullpc/',
                    help='Path to fullpc dataset')
parser.add_argument('--local-data-path',
                    type=str,
                    default='/data1/robotics/local_data',
                    help='Path to local data dataset')

# 2d
parser.add_argument('--feature-dim',
                    type=int,
                    default=128,
                    help='Feature dim for anchornet')
parser.add_argument('--input-h', type=int)
parser.add_argument('--input-w', type=int)
parser.add_argument('--sigma', type=int)
parser.add_argument('--use-depth', type=int, default=1)
parser.add_argument('--use-rgb', type=int, default=1)
parser.add_argument('--use-dropout', type=int, default=1)
parser.add_argument('--dropout-prob', type=float, default=0.2)
parser.add_argument('--iou-threshold', type=float, default=0.25)
parser.add_argument('--ratio', type=int, default=8)
parser.add_argument('--anchor-k', type=int, default=6)
parser.add_argument('--anchor-w', type=float, default=80.0)
parser.add_argument('--anchor-w-hggd', type=float, default=50.0)
parser.add_argument('--min-dis', type=int, default=8)
parser.add_argument('--anchor-z', type=float, default=20.0)
parser.add_argument('--grid-size', type=int, default=20)
parser.add_argument('--loc-a', type=float, default=1)
parser.add_argument('--reg-b', type=float, default=1)
parser.add_argument('--cls-c', type=float, default=1)
parser.add_argument('--use-CE-loss', action='store_true')

# pc
parser.add_argument('--use-fullpc', action='store_true')
parser.add_argument('--anchor-num', type=int)
parser.add_argument('--all-points-num', type=int)
parser.add_argument('--center-num', type=int)
parser.add_argument('--group-num', type=int)
parser.add_argument('--local-grasp-num', type=int)

# grasp detection
parser.add_argument('--heatmap-thres', type=float, default=0.1)
parser.add_argument('--local-k', type=int, default=5)
parser.add_argument('--local-thres', type=float, default=0.1)
parser.add_argument('--rotation-num', type=int, default=1)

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


def grasp_filter(camera_pose, gg):
    rotations = gg.rotations.copy()
    translations = gg.translations.copy()
    # transform to matrix
    T_grasp_in_camera = np.zeros((len(translations), 4, 4))
    T_grasp_in_camera[:, :3, :3] = rotations
    T_grasp_in_camera[:, :3, 3] = translations
    T_grasp_in_camera[:, 3, 3] = 1
    # get camera pose
    T_camera_in_base = camera_pose
    T_grasp_in_base = np.einsum('ij,njk->nik', T_camera_in_base,
                                T_grasp_in_camera)
    # filter
    translations_base = T_grasp_in_base[:, :3, 3]
    print(translations_base.max(0), translations_base.min(0))
    rotations_base = T_grasp_in_base[:, :3, :3]
    mask = np.logical_and(translations_base[:, 2] > 0.01,
                          translations_base[:, 2] < 1)
    # make grasp is along to camera orientation and not that parallel to desk
    mask_parallel = np.logical_and(rotations_base[:, 2, 0] < 0,
                                   rotations[:, 2, 0] > 0)
    mask = np.logical_and(mask, mask_parallel)
    print('grasp before filter ==', len(mask))
    print('grasp after filter ==', mask.sum())
    gg = gg[mask]
    return gg


def inference():
    sceneIds = list(range(args.scene_l, args.scene_r))
    # Create Dataset and Dataloader
    test_dataset = GraspnetPointDataset(args.all_points_num,
                                        args.dataset_path,
                                        args.scene_path,
                                        args.full_pc_path,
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
    graspnet = GraspNet(args.scene_path, camera=camera, split='test')
    SCENE_LIST = test_dataset.scene_list()
    test_data = DataLoader(test_dataset,
                           batch_size=1,
                           pin_memory=True,
                           num_workers=4)

    # stop rot and zoom for validation
    test_data.dataset.unaug()
    test_data.dataset.eval()

    localnet = PointMultiGraspNet(12,
                                  args.anchor_num**2,
                                  anchor_w=args.anchor_w,
                                  feature_dim=None)

    # cuda
    localnet = localnet.cuda()

    # Load checkpoint
    check_point_2 = torch.load(args.checkpoint_path_2)
    localnet.load_state_dict(check_point_2['local'])

    # load checkpoint
    basic_ranges = torch.linspace(-1, 1, args.anchor_num + 1).cuda()
    basic_anchors = (basic_ranges[1:] + basic_ranges[:-1]) / 2
    anchors = {'gamma': basic_anchors, 'beta': basic_anchors}
    anchors['gamma'] = check_point_2['gamma']
    anchors['beta'] = check_point_2['beta']
    logging.info('Using saved anchors')
    logging.info('-> loaded checkpoint 1 %s ' % (args.checkpoint_path_1))
    logging.info('-> loaded checkpoint 2 %s ' % (args.checkpoint_path_2))
    # network eval mode
    localnet.eval()

    results = {
        'correct': 0,
        'failed': 0,
        'loss': 0,
        'losses': {},
        'multi_cls_loss': 0,
        'anchor_loss': 0,
        'cover_cnt': 0,
        'label_cnt': 0
    }
    time_2d, time_data, time_6d, time_colli, time_nms = 0, 0, 0, 0, 0
    random_width = np.array([0.08, 0.10, 0.12])
    random_z_offset = np.array([-10, 0, 20])

    random_combination = np.array(np.meshgrid(random_width,
                                              random_z_offset)).T.reshape(
                                                  -1, 2)
    batch_idx = -1
    vis_id = []
    # vis_id = [_ for _ in range(0, 256)]
    sum_grasp_num = 0
    sum_grasp_width = 0
    with torch.no_grad():
        for rgb, depth, workspace_coord, grasppaths in tqdm(test_data):
            batch_idx += 1

            # get scene points
            view_points, masks, idxs = test_data.dataset.helper.to_scene_points(
                rgb.cuda(), depth.cuda(), include_rgb=True)
            points = view_points[..., :3]
            points_all = points
            view_points = view_points.squeeze()

            ## first execute init center computation
            scene_id = grasppaths[0].split('/')[-3].split('_')[-1]
            ann_id = grasppaths[0].split('/')[-1].split('_')[0]
            rgb_ori = graspnet.loadRGB(int(scene_id), camera, int(ann_id))
            depth_ori = graspnet.loadDepth(int(scene_id), camera,
                                           int(ann_id)).astype(np.float32)
            workspace_coord = graspnet.loadWorkSpace(int(scene_id), camera,
                                                     int(ann_id))

            rgb_ori = cv2.resize(rgb_ori, (640, 360),
                                 interpolation=cv2.INTER_AREA)
            depth_ori = cv2.resize(depth_ori, (640, 360),
                                   interpolation=cv2.INTER_AREA)
            init_centers, init_interval = get_init_2d_center(
                rgb_ori, depth_ori, workspace_coord)

            rect_gg = RectGraspGroup(
                centers=np.array(init_centers, dtype=np.int64),
                heights=np.full((len(init_centers), ), 25),
                widths=np.full((len(init_centers), ), 80),
                depths=np.full((len(init_centers), ),
                               0),  # TODO: different depths
                scores=np.full((len(init_centers), ), 1),
                thetas=np.full((len(init_centers), ), 1.57))
            rect_ggs = [rect_gg]
            pc_group, valid_local_centers, _, _, _ = data_process(
                points_all,
                depth.cuda(),
                rect_ggs,
                len(init_centers),
                args.group_num, (args.input_w, args.input_h),
                grasp_widths=0.10 * np.ones(rect_gg.size),
                min_points=32,
                is_training=False)
            rect_gg = rect_ggs[0]

            # get data time
            if batch_idx > 1:
                time_data += time() - start
            start = time()

            # get gamma and beta classification result
            _, pred_view, offset, theta_cls, theta_offset, widths_reg = localnet(
                pc_group)

            # using sigmoid to norm class map
            theta_cls = torch.clamp(torch.sigmoid(theta_cls),
                                    min=1e-4,
                                    max=1 - 1e-4)
            theta_cls = theta_cls.detach().cpu().numpy().squeeze()
            # clamp regress offset
            theta_offset = torch.clamp(theta_offset.detach(), -0.5,
                                       0.5).cpu().numpy().squeeze()
            widths_reg = torch.clamp(widths_reg.detach(), -0.5,
                                     0.5).cpu().numpy().squeeze()

            # get theta
            thetas, widths_6d = get_thetas_widths(theta_cls,
                                                  theta_offset,
                                                  widths_reg,
                                                  anchor_w=args.anchor_w,
                                                  rotation_num=1)

            # detect 6d grasp from 2d output and 6d output
            pred_grasp, pred_6d_gg = detect_6d_grasp_multi(
                thetas,
                widths_6d,
                pred_view,
                offset,
                valid_local_centers, (args.input_w, args.input_h),
                anchors,
                k=args.local_k)

            # get 6d time
            if batch_idx > 1:
                time_6d += time() - start

            # get collision detect time
            start = time()

            # collision detect
            pred_gg, valid_mask = collision_detect(
                points_all.squeeze(),  # batch_size == 1 when valid
                pred_6d_gg,
                mode='graspnet')
            pred_grasp = pred_grasp[valid_mask]

            # filter grasp
            # camera_pose = test_data.dataset.get_camera_pose(batch_idx - 1)
            # pred_gg = grasp_filter(camera_pose, pred_gg)

            # get collision detect
            if batch_idx > 1:
                time_colli += time() - start
            start = time()

            # Dump results for evaluation
            gg = GraspNetGraspGroup()
            for idx_g, pred_g in enumerate(pred_gg):
                g = GraspNetGrasp(pred_g.score, pred_g.width, pred_g.height,
                                  pred_g.depth, pred_g.rotation.reshape(9, ),
                                  pred_g.translation, -1)
                gg.add(g)

            pred_view_max, _ = torch.max(pred_view, 1)
            topk_values, topk_index = torch.topk(pred_view_max, 16)
            choice_center = rect_gg.centers[
                topk_index.cpu()]  # attention not init_centers

            for point in init_centers:
                cv2.circle(rgb_ori, point, 4, (0, 255, 0), 1)
            for point in choice_center:
                cv2.circle(rgb_ori, point, 4, (0, 255, 0), 5)
            # cv2.namedWindow("image")
            # cv2.imshow('image', cv2.cvtColor(rgb_ori, cv2.COLOR_RGB2BGR))
            # cv2.waitKey(0) #
            # cv2.destroyAllWindows()

            ## execute refined center computation
            refined_centers = get_refined_2d_center(rgb_ori,
                                                    depth_ori,
                                                    choice_center,
                                                    init_interval,
                                                    vis=False)
            # print(refined_centers.shape) # 72, 2

            for rc in random_combination:  # iteration different scale of width and offset

                rect_gg = RectGraspGroup(
                    centers=refined_centers,
                    heights=np.full((len(refined_centers), ), 25),
                    widths=np.full((len(refined_centers), ), 80),
                    depths=np.full((len(refined_centers), ),
                                   0),  # TODO: different depths
                    scores=np.full((len(refined_centers), ), 1),
                    thetas=np.full((len(refined_centers), ), 1.57))

                rect_gg.depths = rc[1] * np.ones(
                    rect_gg.size)  # choose rect_gg offset from {-20, 0, 20}
                random_grasp_widths = rc[0] * np.ones(
                    rect_gg.size
                )  # choose rect_gg width from {0.08, 0.10, 0.12}
                rect_ggs = [rect_gg]
                pc_group, valid_local_centers, _, _, _ = data_process(
                    points_all,
                    depth.cuda(),
                    rect_ggs,
                    len(refined_centers),
                    args.group_num, (args.input_w, args.input_h),
                    grasp_widths=random_grasp_widths,
                    min_points=32,
                    is_training=False)
                rect_gg = rect_ggs[0]
                # print(valid_local_centers)
                # get data time
                if batch_idx > 1:
                    time_data += time() - start
                start = time()

                # vispc1 = o3d.geometry.PointCloud()
                # vispc1.points = o3d.utility.Vector3dVector(valid_local_centers[0][:, :3].cpu().numpy())
                # colors = np.concatenate((np.ones((len(valid_local_centers[0][:, :3].cpu().numpy()), 1)), np.zeros((len(valid_local_centers[0][:, :3].cpu().numpy()), 1)), np.zeros((len(valid_local_centers[0][:, :3].cpu().numpy()), 1))), 1)
                # vispc1.colors = o3d.utility.Vector3dVector(colors)
                # vispc2 = o3d.geometry.PointCloud()
                # vispc2.points = o3d.utility.Vector3dVector(view_points[:, :3].cpu().numpy())
                # frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
                #     size=0.05)
                # o3d.visualization.draw_geometries([vispc1, vispc2, frame])

                # get gamma and beta classification result
                _, pred_view, offset, theta_cls, theta_offset, widths_reg = localnet(
                    pc_group)

                # using sigmoid to norm class map
                theta_cls = torch.clamp(torch.sigmoid(theta_cls),
                                        min=1e-4,
                                        max=1 - 1e-4)
                theta_cls = theta_cls.detach().cpu().numpy().squeeze()
                # clamp regress offset
                theta_offset = torch.clamp(theta_offset.detach(), -0.5,
                                           0.5).cpu().numpy().squeeze()
                widths_reg = torch.clamp(widths_reg.detach(), -0.5,
                                         0.5).cpu().numpy().squeeze()

                # get theta
                thetas, widths_6d = get_thetas_widths(theta_cls,
                                                      theta_offset,
                                                      widths_reg,
                                                      anchor_w=args.anchor_w,
                                                      rotation_num=1)

                # detect 6d grasp from 2d output and 6d output
                pred_grasp, pred_6d_gg = detect_6d_grasp_multi(
                    thetas,
                    widths_6d,
                    pred_view,
                    offset,
                    valid_local_centers, (args.input_w, args.input_h),
                    anchors,
                    k=args.local_k)

                # get 6d time
                if batch_idx > 1:
                    time_6d += time() - start

                # get collision detect time
                start = time()

                # collision detect
                pred_gg, valid_mask = collision_detect(
                    points_all.squeeze(),  # batch_size == 1 when valid
                    pred_6d_gg,
                    mode='graspnet')
                pred_grasp = pred_grasp[valid_mask]

                # filter grasp
                # camera_pose = test_data.dataset.get_camera_pose(batch_idx - 1)
                # pred_gg = grasp_filter(camera_pose, pred_gg)

                # get collision detect
                if batch_idx > 1:
                    time_colli += time() - start
                start = time()

                # Dump results for evaluation
                # gg = GraspNetGraspGroup()
                for idx_g, pred_g in enumerate(pred_gg):
                    g = GraspNetGrasp(pred_g.score, pred_g.width,
                                      pred_g.height, pred_g.depth,
                                      pred_g.rotation.reshape(9, ),
                                      pred_g.translation, -1)
                    gg.add(g)

            gg = gg.nms(0.03, 30 / 180 * np.pi)
            gg = gg.sort_by_score()
            if batch_idx > 1:
                time_nms += time() - start
            pred_gg = OurGraspGroup(translations=gg.translations,
                                    rotations=gg.rotation_matrices,
                                    heights=gg.heights,
                                    widths=gg.widths,
                                    depths=gg.depths,
                                    scores=gg.scores,
                                    object_ids=gg.object_ids)

            if batch_idx in vis_id:
                print('pred gg ==', len(pred_gg))
                grasp_geo = pred_gg.to_open3d_geometry_list()
                cloud = view_points[:, :3].cpu().numpy()
                # cloud[:, 0] += 0.8
                rgb = view_points[:, 3:6].cpu().numpy()
                vispc = o3d.geometry.PointCloud()
                vispc.points = o3d.utility.Vector3dVector(cloud)
                vispc.colors = o3d.utility.Vector3dVector(rgb)
                o3d.visualization.draw_geometries([vispc] + grasp_geo)

            log_str = f'{batch_idx // 256}:{batch_idx % 256}  pred 2d num: {rect_gg.size}'
            log_str += f'\npred 6d num: {len(pred_6d_gg)}  no-colli: {valid_mask.sum()}  nms: {len(gg)}'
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
        torch.backends.cudnn.benchmark = True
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
