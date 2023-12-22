import argparse
import random
from time import time

import numpy as np
import open3d as o3d
import torch
from challenge_grasp.localgrasp.dataset.config import camera
from challenge_grasp.localgrasp.dataset.evaluation import (
    collision_detect, detect_6d_grasp_multi, get_thetas)
from challenge_grasp.localgrasp.dataset.grasp import \
    GraspGroup as OurGraspGroup
from challenge_grasp.localgrasp.dataset.pc_dataset_tools import euclid_distance
from challenge_grasp.localgrasp.dataset.utils import PointCloudHelper
from challenge_grasp.localgrasp.models.localgraspnet import PointMultiGraspNet
from challenge_grasp.localgrasp.ourgraspnetAPI import Grasp as GraspNetGrasp
from challenge_grasp.localgrasp.ourgraspnetAPI import \
    GraspGroup as GraspNetGraspGroup
from challenge_grasp.localgrasp.train_utils import *
from pytorch3d.ops import sample_farthest_points


def hggd_parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--checkpoint-path',
        default=
        '/home/tw/code/challengegrasp/challenge_grasp/localgrasp/logs/230717_105114_graspnet_realsense_infoadd_128c_randomwd_gth/epoch_13_acc_0.918_cover_0.773'
    )

    # 2d
    parser.add_argument('--input-h', type=int, default=360)
    parser.add_argument('--input-w', type=int, default=640)
    parser.add_argument('--anchor-w', type=float, default=50.0)
    parser.add_argument(
        '--intrinsics',
        type=list,
        default=[]
        # default=[[927.1997, 0, 640], [0, 927.1997, 360], [0, 0, 1]],
        # # default=[[463.6, 0., 320.], [0., 463.6, 180.], [0., 0., 1.]],
    )
    # pc
    parser.add_argument('--all-points-num', type=int, default=51200)
    parser.add_argument('--anchor-num', type=int, default=7)
    parser.add_argument('--group-num', type=int, default=512)

    # grasp detection
    parser.add_argument('--local-k', type=int, default=5)
    parser.add_argument('--local-thres', type=float, default=0.1)

    # others
    parser.add_argument('--random-seed',
                        type=int,
                        default=123,
                        help='Random seed')
    args = parser.parse_args()
    return args


def init(args):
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
    intrinsics = np.array(args.intrinsics)
    helper = PointCloudHelper(args.all_points_num,
                              intrin=intrinsics,
                              img_size=(args.input_h, args.input_w))
    localnet = PointMultiGraspNet(12,
                                  args.anchor_num**2,
                                  anchor_w=args.anchor_w,
                                  feature_dim=None)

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
    logging.info('-> loaded checkpoint %s ' % (args.checkpoint_path))
    # network eval mode
    localnet.eval()

    return localnet, anchors, helper


def get_group_pc(pc: torch.Tensor,
                 local_centers,
                 group_num,
                 random_grasp_widths,
                 min_points=32,
                 is_training=False,
                 mode='fps'):
    batch_size, feature_len = pc.shape[0], pc.shape[2]
    pc_group = torch.zeros((0, group_num, feature_len),
                           dtype=torch.float32,
                           device='cuda')
    # get grasp width for pc segmentation

    grasp_widths = [random_grasp_widths]
    # print(grasp_widths[0].mean())
    valid_local_centers = []
    valid_center_masks = []
    # get the points around one scored center
    if mode == 'fps':
        for i in range(batch_size):  # batch_size=1 for generating local data
            # deal with empty input
            if len(local_centers[i]) == 0:
                # no need to append pc_group
                valid_local_centers.append(local_centers[i])
                valid_center_masks.append(
                    torch.ones((0, ), dtype=torch.bool, device='cuda'))
                continue
            # cal distance and get masks (for all centers)
            dis = euclid_distance(local_centers[i], pc[i])
            # using grasp width for ball segment
            grasp_widths_tensor = torch.from_numpy(grasp_widths[i]).to(
                device='cuda', dtype=torch.float32)[..., None]
            # add noise when trainning
            width_scale = 1
            if is_training:
                # 0.8 ~ 1.2
                width_scale = 0.8 + 0.4 * torch.rand(
                    (len(grasp_widths_tensor), 1), device='cuda')
            masks = (dis < grasp_widths_tensor * width_scale)
            # select valid center from all center
            center_cnt = len(local_centers[i])
            valid_mask = torch.ones((center_cnt, ),
                                    dtype=torch.bool,
                                    device='cuda')
            # concat pc first
            max_pc_cnt = max(group_num, masks.sum(1).max())
            partial_pcs = torch.zeros((center_cnt, max_pc_cnt, feature_len),
                                      device='cuda')
            lengths = torch.zeros((center_cnt, ), device='cuda')
            for j in range(center_cnt):
                # seg points
                partial_points = pc[i, masks[j]]
                point_cnt = partial_points.shape[0]
                if point_cnt < group_num:
                    if point_cnt >= min_points:
                        if point_cnt == 0:
                            partial_points = torch.zeros(
                                (group_num, feature_len))
                            point_cnt = group_num
                        else:
                            idxs = torch.randint(point_cnt, (group_num, ),
                                                 device='cuda')
                            # idxs = np.random.choice(point_cnt, group_num, replace=True)
                            partial_points = partial_points[idxs]
                            point_cnt = group_num
                    else:
                        valid_mask[j] = False
                        lengths[j] = group_num
                        continue
                partial_pcs[j, :point_cnt] = partial_points
                lengths[j] = point_cnt
            # add a little noise to avoid repeated points
            partial_pcs[..., :3] += torch.randn(partial_pcs.shape[:-1] + (3, ),
                                                device='cuda') * 2e-3

            # doing fps
            _, idxs = sample_farthest_points(partial_pcs[..., :3],
                                             lengths=lengths,
                                             K=group_num,
                                             random_start_point=True)
            # mv center of pc to (0, 0, 0), stack to pc_group
            temp_idxs = idxs[..., None].repeat(1, 1, feature_len)
            cur_pc = torch.gather(partial_pcs, 1, temp_idxs)
            cur_pc = cur_pc[valid_mask]
            cur_pc[..., :3] = cur_pc[
                ..., :3] - local_centers[i][valid_mask][:, None]
            pc_group = torch.concat([pc_group, cur_pc], 0)
            # stack pc and get valid center list
            valid_local_centers.append(local_centers[i][valid_mask])
            valid_center_masks.append(valid_mask)

        return pc_group, valid_local_centers, valid_center_masks


def inference(args, localnet, pc_group):

    if pc_group.shape[1] != args.group_num:
        print(
            f'input group shape == {pc_group.shape}, please sample to 512 point'
        )

    random_width = np.array([0.08, 0.10, 0.12])
    random_z_offset = np.array([-10, 0, 20])

    random_combination = np.array(np.meshgrid(random_width,
                                              random_z_offset)).T.reshape(
                                                  -1, 2)
    batch_idx = -1
    # bad scene: [5, 7, 11, 13, 14, 20, 24, 25]
    # vis_id = [1, 2, 3, 4, 5, 6]
    vis_id = []
    # vis_id = [_ for _ in range(0, 256)]
    with torch.no_grad():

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
        thetas, widths_6d = get_thetas(theta_cls,
                                       theta_offset,
                                       widths_reg,
                                       anchor_w=args.anchor_w)

        return pred_view, offset, thetas, widths_6d


def post_processing(args, view_points, pred_view, offset, thetas, widths_6d,
                    centers_3d, anchors):

    # detect 6d grasp
    pred_grasp, pred_6d_gg = detect_6d_grasp_multi(thetas,
                                                   widths_6d,
                                                   pred_view,
                                                   offset, [centers_3d],
                                                   (args.input_w, args.input_h),
                                                   anchors,
                                                   k=args.local_k)

    # collision detect
    pred_gg, valid_mask = collision_detect(
        view_points[:, :3],  # batch_size == 1 when valid
        pred_6d_gg,
        mode='graspnet')
    pred_grasp = pred_grasp[valid_mask]

    # Dump results for evaluation
    gg = GraspNetGraspGroup()
    for idx_g, pred_g in enumerate(pred_gg):
        g = GraspNetGrasp(pred_g.score, pred_g.width,
                          pred_g.height, pred_g.depth,
                          pred_g.rotation.reshape(9, ), pred_g.translation, -1)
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

    print('pred gg ==', len(pred_gg))
    grasp_geo = pred_gg.to_open3d_geometry_list()[:5]
    cloud = view_points[:, :3].cpu().numpy()
    # cloud[:, 0] += 0.8
    vispc = o3d.geometry.PointCloud()
    vispc.points = o3d.utility.Vector3dVector(cloud)
    o3d.visualization.draw_geometries([vispc] + grasp_geo)

    return pred_gg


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
    # net_desc = datetime.datetime.now().strftime('%y%m%d_%H%M%S')
    # net_desc = net_desc + '_' + args.description
    # net_desc = 'graspnet_test' + net_desc

    # save_folder = os.path.join(args.logdir, net_desc)
    # if not os.path.exists(save_folder):
    #     os.makedirs(save_folder)

    # # Save commandline args
    # if args is not None:
    #     params_path = os.path.join(save_folder, 'commandline_args.json')
    #     with open(params_path, 'w') as f:
    #         json.dump(vars(args), f)

    # # Initialize logging
    # logging.root.handlers = []
    # logging.basicConfig(
    #     level=logging.INFO,
    #     filename='{0}/{1}.log'.format(save_folder, 'log'),
    #     format=
    #     '[%(asctime)s] {%(pathname)s:%(lineno)d} %(levelname)s - %(message)s',
    #     datefmt='%H:%M:%S')
    # # set up logging to console
    # console = logging.StreamHandler()
    # console.setLevel(logging.DEBUG)
    # # set a format which is simpler for console use
    # formatter = logging.Formatter('%(name)-12s: %(levelname)-8s %(message)s')
    # console.setFormatter(formatter)
    # # add the handler to the root logger
    # logging.getLogger('').addHandler(console)

    localnet = PointMultiGraspNet(12,
                                  args.anchor_num**2,
                                  anchor_w=args.anchor_w,
                                  feature_dim=None)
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
    logging.info('-> loaded checkpoint %s ' % (args.checkpoint_path))
    # network eval mode
    localnet.eval()

    pc_group = torch.rand(2, 512, 3).cuda()
    centers_3d = torch.rand(2, 3)
    pred_view, offset, thetas, widths_6d = inference(localnet, pc_group)

    post_processing(pred_grasp, pred_6d_gg, view_points)
