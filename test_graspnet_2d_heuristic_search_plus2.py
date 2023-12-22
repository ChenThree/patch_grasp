import argparse
import os
import random
from time import sleep, time

import cupoch
import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as nnf
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader
from tqdm import tqdm

# from z_2d_heuristic_search_plus1 import get_refined_2d_center
from dataset.config import camera
from dataset.evaluation import (collision_detect, detect_6d_grasp_multi,
                                get_thetas_widths)
from dataset.grasp import Grasp
from dataset.grasp import GraspGroup as OurGraspGroup
from dataset.grasp import RectGraspGroup
from dataset.graspnet_dataset import GraspnetPointDataset, PartGraspDataset
from dataset.pc_dataset_tools import data_process, select_2d_center
from heuristic_search import (get_init_2d_center, get_refined_2d_center,
                              refined_center_nms)
from models.localgraspnet import PointMultiGraspNet
from customgraspnetAPI import Grasp as GraspNetGrasp
from customgraspnetAPI import GraspGroup as GraspNetGraspGroup
from customgraspnetAPI import GraspNet, GraspNetEval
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
parser.add_argument('--full-pc-path',
                    type=str,
                    default='/data1/robotics/graspnet_fullpc/',
                    help='Path to fullpc dataset')
parser.add_argument('--local-data-path',
                    type=str,
                    default='/data1/robotics/local_data',
                    help='Path to local data dataset')

# 2d
parser.add_argument('--input-h', type=int)
parser.add_argument('--input-w', type=int)
parser.add_argument('--anchor-w', type=float, default=80.0)
parser.add_argument('--anchor-z', type=float, default=20.0)

# pc
parser.add_argument('--mode', type=str, default='pointmlp')
parser.add_argument('--embed-dim', type=int, default=16)
parser.add_argument('--use-fullpc', action='store_true')
parser.add_argument('--anchor-num', type=int)
parser.add_argument('--all-points-num', type=int)
parser.add_argument('--center-num', type=int)
parser.add_argument('--group-num', type=int)

# heuristic
parser.add_argument('--init-ratio', type=int)
parser.add_argument('--stages', type=int)

# grasp detection
parser.add_argument('--local-k', type=int, default=10)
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

eps = 1e-6


def heuristic_search(args,
                     localnet,
                     points_all,
                     depth,
                     upsize,
                     cur_heatmap,
                     centers,
                     idx_centers,
                     zoom_factor=None):
    # random wd
    center_num = len(centers)
    if center_num > 0:
        rect_gg = RectGraspGroup(centers=centers,
                                 heights=np.full((center_num, ), 25),
                                 depths=np.full((center_num, ), 0))
        # seg local regions
        pc_group, valid_local_centers, _, _, _, _ = data_process(
            points_all,
            depth.cuda(), [rect_gg],
            len(centers),
            args.group_num, (args.input_w, args.input_h),
            grasp_widths=np.full((center_num, ), 0.10),
            min_points=0,
            is_training=False)

        # inference
        _, pred, offset, theta_cls, theta_offset, width_reg = localnet(pc_group)
        # get local mean score
        pred_max = torch.sigmoid(pred).max(1)[0]

        # update heatmap
        refine_heatmap = cur_heatmap.copy()
        refine_heatmap = np.reshape(refine_heatmap, (-1, ), 'F')
        # effect on area
        adjust_heatmap = np.zeros(refine_heatmap.shape)
        adjust_heatmap[idx_centers] = pred_max.cpu().numpy(
        ) - refine_heatmap[idx_centers]
        adjust_heatmap = np.reshape(adjust_heatmap, cur_heatmap.shape, 'F')
        sigma = 0.25 * zoom_factor
        adjust_heatmap = zoom_factor * gaussian_filter(adjust_heatmap,
                                                       sigma=sigma)
        refine_heatmap = np.reshape(refine_heatmap, cur_heatmap.shape, 'F')
        # plt.subplot(131)
        # plt.imshow(refine_heatmap, cmap='jet')
        # plt.colorbar()
        # plt.subplot(132)
        # plt.imshow(adjust_heatmap, cmap='jet')
        # plt.colorbar()
        # plt.subplot(133)
        # plt.imshow(refine_heatmap + adjust_heatmap, cmap='jet')
        # plt.colorbar()
        # plt.show()
        # plt.savefig('adjust.png', dpi=400)
        # plt.close()
        # sleep(2)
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

    test_dataset = PartGraspDataset(args.scene_path, args.local_data_path,
                                    sceneIds, args.all_points_num)

    SCENE_LIST = test_dataset.scene_list()
    test_data = DataLoader(test_dataset,
                           batch_size=1,
                           pin_memory=True,
                           num_workers=0)

    localnet = PointMultiGraspNet(args.anchor_num**2,
                                  mode=args.mode,
                                  embed_dim=args.embed_dim,
                                  theta_k_cls=6,
                                  dim_expansion=[4, 4],
                                  pre_blocks=[1, 1],
                                  pos_blocks=[1, 1],
                                  k_neighbors=[16, 16],
                                  reducers=[4, 4],
                                  anchor_w=80.0,
                                  dropout_p=0.2)

    # cuda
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
    logging.info('-> loaded checkpoint 1 %s ' % (args.checkpoint_path))
    # network eval mode
    localnet.eval()

    random_width = np.array([0.08, 0.10, 0.12])
    random_z_offset = np.array([-20, 0, 20])
    random_combination = np.array(np.meshgrid(random_width,
                                              random_z_offset)).T.reshape(
                                                  -1, 2)

    time_init, time_iter, time_detect = 0, 0, 0
    batch_idx = -1
    vis_heatmap = True
    vis_id = []
    sum_grasp_num, sum_grasp_width = 0, 0
    with torch.no_grad():
        for rgb, depth, workspace, grasppaths in tqdm(test_data,
                                                      desc='test',
                                                      ncols=80):
            batch_idx += 1

            # get scene points
            points_all, _, _ = test_data.dataset.helper.to_scene_points(
                rgb.cuda(), depth.cuda(), include_rgb=True)
            rgb_ori = cv2.resize(rgb.cpu().numpy().squeeze().transpose(2, 1, 0),
                                 (640, 360),
                                 interpolation=cv2.INTER_AREA)

            torch.cuda.synchronize()
            start = time()

            # process workspace into [min_row, min_col, max_row, max_col]
            workspace = workspace[0].numpy() // 2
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
                                                      points_all,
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
            # cur_heatmap = np.pad(cur_heatmap, (1, 1), mode='constant', constant_values=0.1)
            # cur_heatmap = np.pad(cur_heatmap, (1, 1), mode='symmetric')
            new_size = (cur_heatmap.shape[1] * upsize,
                        cur_heatmap.shape[0] * upsize)
            cur_heatmap = cv2.resize(cur_heatmap, new_size, cv2.INTER_LINEAR)
            heatmaps.append(np.copy(cur_heatmap))
            zoom_factor *= upsize

            if batch_idx > 0:
                time_init += time() - start
                start = time()

            # iterative search
            for iter in range(1, len(params)):
                # get new centers
                center_num, grasp_nms, grid_size = params[iter][1:]
                centers = select_2d_center(cur_heatmap,
                                           center_num * 8,
                                           grid_size=grid_size,
                                           use_grid_max=True,
                                           overlap=0)[0]
                refined_centers, idx_centers, centers_all = refined_center_nms(
                    cur_heatmap.shape[0], centers, init_interval, zoom_factor,
                    workspace, centers_all, center_num, grasp_nms)
                # print(len(refined_centers))
                # search
                upsize = params[iter][0]
                cur_heatmap, _, output = heuristic_search(
                    args,
                    localnet,
                    points_all,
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

            gg = GraspNetGraspGroup()
            # using sigmoid to norm class map
            theta_cls = torch.clamp(torch.sigmoid(theta_clss),
                                    min=eps,
                                    max=1 - eps)
            theta_cls = theta_cls.cpu().numpy()
            # clamp regress offset
            theta_offset = torch.clamp(theta_offsets, -0.5, 0.5).cpu().numpy()
            width_reg = torch.clamp(width_regs, -0.5, 0.5).cpu().numpy()
            # get theta
            thetas, widths_6d = get_thetas_widths(theta_cls,
                                                  theta_offset,
                                                  width_reg,
                                                  anchor_w=args.anchor_w,
                                                  rotation_num=1)

            # detect 6d grasp from 2d output and 6d output
            pred_grasp, pred_6d_gg = detect_6d_grasp_multi(
                thetas,
                widths_6d,
                preds,
                offsets, [valid_local_centers], (args.input_w, args.input_h),
                anchors,
                k=args.local_k)

            # collision detect
            points_all = points_all.squeeze()
            pred_gg, valid_mask = collision_detect(
                points_all,  # batch_size == 1 when valid
                pred_6d_gg,
                mode='graspnet')
            pred_grasp = pred_grasp[valid_mask]

            # Dump results for evaluation
            # gg = GraspNetGraspGroup()
            for pred_g in pred_gg:
                g = GraspNetGrasp(pred_g.score, pred_g.width, pred_g.height,
                                  pred_g.depth, pred_g.rotation.reshape(9, ),
                                  pred_g.translation, -1)
                gg.add(g)

            gg = gg.nms(0.03, 30 / 180 * np.pi)
            gg = gg.sort_by_score()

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
                cloud = points_all[:, :3].cpu().numpy()
                rgb = points_all[:, 3:6].cpu().numpy()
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
    # evaluate(save_folder)
