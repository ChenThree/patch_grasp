import logging

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from dataset.config import camera, get_camera_intrinsic
from dataset.grasp import RectGraspGroup
from dataset.graspnet_dataset import GraspnetPointDataset
from dataset.pc_dataset_tools import (center2dtopc, data_process,
                                      get_center_group_label)
from train_utils import *

use_objmask = True
with_pc = True
# our gripper setting, all following hyperparameters should be changed in the same time
gripper_width = 0.10  # make -1 < log(width) < 1
anchor_z = 20.0  # set due to data set grasp pos distribution
alpha = 0.02  # norm grasp space center range in meter
random_size = False
beta = 0.10  # patch size (beta / 2, beta) in meter
# larger -> larger perceptive region, samller -> better preserver regional features

parser = argparse.ArgumentParser()

parser.add_argument('--epochs', type=int, default=1)
parser.add_argument('--batch-size', type=int, default=1)

# dataset
parser.add_argument('--scene-l', type=int, default=0)
parser.add_argument('--scene-r', type=int, default=101)
parser.add_argument('--grasp-count', type=int, default=5000)
parser.add_argument('--num-workers', type=int, default=4)
parser.add_argument(
    '--dataset-path',
    type=str,
    default=f'/data/grasp_group/6dto2drefine_{camera}_0.01x30x0.01~0.15')
parser.add_argument('--scene-path',
                    type=str,
                    default='/ssd1/grasp_group/graspnet')
parser.add_argument('--fullpc-path',
                    type=str,
                    default='/data/grasp_group/graspnet_fullpc/',
                    help='Path to fullpc dataset')
parser.add_argument(
    '--gtdepth-path',
    type=str,
    default='/data/grasp_group/graspnet_fullpc_singleview_realsense/',
    help='Path to gtdepth dataset')
parser.add_argument('--local-data-path',
                    type=str,
                    default=None,
                    help='Path to local data dataset')

# 2d
parser.add_argument('--input-h', type=int, default=360)
parser.add_argument('--input-w', type=int, default=640)
parser.add_argument('--sigma', type=int, default=8)
parser.add_argument('--thres', type=float, default=0.1)  # center sample thres
parser.add_argument('--ratio', type=int, default=8)
parser.add_argument('--anchor-k', type=int, default=6)
parser.add_argument('--anchor-z', type=float, default=20)
parser.add_argument('--anchor-w', type=float, default=75)
parser.add_argument('--grid-size', type=int,
                    default=12)  # 8 for kinect, 12 for realsense
parser.add_argument('--min-dis', type=int,
                    default=12)  # 8 for kinect, 12 for realsense

# pc
parser.add_argument('--all-points-num', type=int, default=25600)
parser.add_argument('--center-num', type=int, default=256)
parser.add_argument('--group-num', type=int, default=512)
parser.add_argument('--local-grasp-num', type=int, default=1000)

# patches
parser.add_argument('--patch-size', type=int, default=64)
parser.add_argument('--adaptive-patch',
                    action='store_true',
                    help='whether to use adaptive local patch grid size')

# others
size_str = f'{beta}' if random_size else f'fixed{beta}'
dir_name = f'local_{camera}_obj_{alpha}-{size_str}_256x64'
parser.add_argument('--savedir',
                    type=str,
                    default=f'/ssd2/grasp_group/{dir_name}',
                    help='Data saving directory')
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

if not os.path.exists(args.savedir):
    os.makedirs(args.savedir)


def random_select_centers(heatmap, center_num, thres=0.01):
    available_x, available_y = np.nonzero(heatmap > thres)
    available_centers = np.stack([available_x, available_y], axis=1)
    idxs = random.sample(range(len(available_centers)), center_num)
    return available_centers[idxs]


@torch.no_grad()
def process(epoch, train_data: torch.utils.data.DataLoader, args):
    train_data.dataset.unaug()
    train_data.dataset.eval()

    # get obj mask path
    train_data.dataset.maskpath = []
    for x in tqdm(train_data.dataset.sceneIds_zfill,
                  desc='Loading data path...'):
        for img_num in range(256):
            train_data.dataset.maskpath.append(
                os.path.join(args.scene_path, 'scenes', x, camera, 'label',
                             str(img_num).zfill(4) + '.png'))

    # log loss stat
    batch_idx = -1
    valid_center_num = 0
    for anchor_data, rgbs, depths, grasppaths, gtdepths, fullpcs in tqdm(
            train_data, desc='train', ncols=80):
        batch_idx += 1
        # get scene points and xyz maps
        if with_pc:
            points, _, _ = train_data.dataset.helper.to_scene_points(
                rgbs.cuda(), depths.cuda(), include_rgb=False)
            gtpcs, _, _ = train_data.dataset.helper.to_scene_points(
                rgbs.cuda(), gtdepths.cuda(), include_rgb=False)
        xyzs = train_data.dataset.helper.to_xyz_maps(depths.cuda())
        gtxyzs = train_data.dataset.helper.to_xyz_maps(gtdepths.cuda())
        # get labels
        all_grasp_labels = []
        for grasppath in grasppaths:
            all_grasp_labels.append(np.load(grasppath))

        idx = anchor_data[2].numpy().squeeze()
        grasp_label = train_data.dataset.load_grasp_labels(idx)
        gt_rect_gg = RectGraspGroup()
        gt_rect_gg.load_from_dict(grasp_label)

        # get centers from blurred gt heatmap or obj mask
        if use_objmask:
            gt_heatmap = cv2.imread(train_data.dataset.maskpath[batch_idx],
                                    cv2.IMREAD_UNCHANGED)
            gt_heatmap = (gt_heatmap > 0).T.astype(np.float32)
            gt_heatmap = cv2.resize(gt_heatmap, (args.input_h, args.input_w))
            gt_heatmap = gaussian_filter(gt_heatmap, sigma=args.sigma)
            # print(gt_heatmap.shape)
        else:
            gt_heatmap = anchor_data[1][0].cpu().numpy().squeeze()

        centers = random_select_centers(gt_heatmap,
                                        args.center_num,
                                        thres=args.thres)
        # plt.subplot(121)
        # plt.imshow(gt_heatmap.T > args.thres, cmap='jet')
        # plt.subplot(122)
        # plt.imshow(rgbs.squeeze().T)
        # plt.scatter(centers[:, 0] * 2, centers[:, 1] * 2, c='red', s=1)
        # plt.savefig('gt_heatmap.png')
        # raise RuntimeError

        # seg local pcs
        # set rect_gg offset to random.rand -0.02~0.02 (old)
        # set rect_gg width to random.rand 0.06~0.12 (old)
        rect_gg = RectGraspGroup(centers=centers,
                                 depths=anchor_z *
                                 (2 * np.random.rand(args.center_num) - 1))
        if random_size:
            random_grasp_widths = beta * 2**(np.random.rand(args.center_num) -
                                             1)
        else:
            random_grasp_widths = np.full((args.center_num, ), beta)

        rect_ggs = [rect_gg]
        if with_pc:
            fullpc_group, valid_local_centers, random_grasp_widths_mask, full_pc_group_ori, full_lengths, _ = data_process(
                gtpcs.cuda(),
                depths.cuda(),
                rect_ggs,
                args.center_num,
                args.group_num, (args.input_w, args.input_h),
                grasp_widths=random_grasp_widths,
                is_training=False,
                min_points=256)

            pc_group, _, _, pc_group_ori, lengths, _ = data_process(
                points,
                depths.cuda(),
                rect_ggs,
                args.center_num,
                args.group_num, (args.input_w, args.input_h),
                grasp_widths=random_grasp_widths_mask,
                is_training=False,
                min_points=0)
        else:
            # select partial pc centers
            valid_local_centers, valid_depth_masks = center2dtopc(
                rect_ggs,
                args.center_num,
                depths.cuda(), (args.input_w, args.input_h),
                append_random_center=False,
                is_training=False)
            random_grasp_widths_mask = random_grasp_widths[valid_depth_masks]

        # seg local patches
        xyzs = xyzs.cpu().numpy().squeeze()
        gtxyzs = gtxyzs.cpu().numpy().squeeze()
        # z, gt_z, base_x, base_y
        base_x = train_data.dataset.helper.points_x
        base_y = train_data.dataset.helper.points_y
        base_xy = torch.stack([base_x, base_y], 0).cpu().numpy()
        # (7, W, H): RGB D D_gt XY_base
        rgbd = np.concatenate([rgbs.squeeze(), xyzs[2:3], gtxyzs[2:3], base_xy],
                              0)
        rgbd = torch.from_numpy(rgbd).cuda()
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
        centers_t = ratio * torch.from_numpy(rect_ggs[0].centers).cuda()  # N, 2
        # calculate grid pos in original image
        grid_idxs = grid_idxs[None].expand(len(centers_t), -1, -1, -1)
        if args.adaptive_patch:
            # adaptive radius
            intrinsics = get_camera_intrinsic()
            fx = intrinsics[0, 0]
            radius = torch.from_numpy(random_grasp_widths_mask).to(
                dtype=torch.float32, device='cuda')
            # radius = torch.full((len(centers_t), ), 0.10, device='cuda')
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
        local_patches = F.grid_sample(rgbd[None].expand(len(centers_t), -1, -1,
                                                        -1),
                                      grid_idxs,
                                      mode='nearest',
                                      align_corners=False)
        local_patches = local_patches.cpu().numpy().transpose(0, 3, 2, 1)

        # print(local_patches.shape)
        # idx = random.randint(0, 40)
        # plt.subplot(131)
        # plt.imshow(rgbd.cpu().numpy().transpose(1, 2, 0)[..., :3])
        # plt.subplot(132)
        # plt.imshow(local_patches[idx, ..., :3])
        # plt.subplot(133)
        # plt.imshow(local_patches[idx, ..., -3])
        # plt.savefig('local_patch.png', dpi=400)
        # from time import sleep
        # sleep(1)

        # check pc_group
        if with_pc and pc_group.shape[0] == 0:
            print('No partial point clouds')
            continue

        # get nearest grasp labels
        gg_labels_tensor, _ = get_center_group_label(valid_local_centers,
                                                     all_grasp_labels,
                                                     args.local_grasp_num,
                                                     dis=alpha)
        # save data
        if with_pc:
            pc_group = pc_group.cpu().numpy()
            fullpc_group = fullpc_group.cpu().numpy()
            pc_group_ori = pc_group_ori[0].cpu().numpy()
            full_pc_group_ori = full_pc_group_ori[0].cpu().numpy()
            lengths = lengths.cpu().numpy()
            full_lengths = full_lengths.cpu().numpy()

        gg_labels = []
        for g in gg_labels_tensor:
            gg_labels.append(g.cpu().numpy().astype(np.float32))
            valid_center_num += len(g) > 0

        # log center stats
        if batch_idx % 100 == 0 and batch_idx > 0:
            print(
                f'valid center == {valid_center_num / args.center_num / batch_idx:.3f}'
            )

        scene_idx = grasppaths[0].split('/')[-3]
        anno_idx = grasppaths[0].split('/')[-1].split('_')[0]

        scene_dir = os.path.join(args.savedir, scene_idx)
        if not os.path.exists(scene_dir):
            os.makedirs(scene_dir)

        centers = valid_local_centers[0].cpu().numpy().astype(np.float32)
        cur_grasps = np.array(gg_labels, dtype=object)

        file_path = os.path.join(scene_dir, f'{anno_idx}.npz')
        if with_pc:
            np.savez(
                file_path,
                centers=centers,
                pcs=pc_group.astype(np.float16),
                full_pcs=fullpc_group.astype(np.float16),
                patches=local_patches.astype(np.float16),
                # lengths=lengths,
                # full_lengths=full_lengths,
                # pcs_ori=pc_group_ori,
                # full_pcs_ori=full_pc_group_ori,
                grasps=cur_grasps)
        else:
            np.savez(file_path,
                     centers=valid_local_centers[0].cpu().numpy().astype(
                         np.float32),
                     patches=local_patches.astype(np.float16),
                     grasps=cur_grasps)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def prepare_dataset_logger(args):
    # multiprocess
    # mp.set_start_method('spawn')
    # set torch and gpu setting
    np.set_printoptions(precision=4, suppress=True)
    torch.set_printoptions(precision=4, sci_mode=False)
    torch.set_num_threads(8)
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

    save_folder = args.savedir
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # Save commandline args
    if args is not None:
        params_path = os.path.join(save_folder, 'commandline_args.json')
        with open(params_path, 'w') as f:
            json.dump(vars(args), f)


def run():
    # Load Dataset
    prepare_dataset_logger(args)
    logging.info('Loading Dataset...')
    sceneIds = list(range(args.scene_l, args.scene_r))
    Dataset = GraspnetPointDataset(args.all_points_num,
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
                                   anchor_w=args.anchor_w,
                                   grasp_count=args.grasp_count,
                                   output_size=(args.input_w, args.input_h),
                                   min_dis=args.min_dis,
                                   random_rotate=False,
                                   random_zoom=False)
    logging.info('Training size: {}'.format(len(Dataset)))

    g = torch.Generator()
    g.manual_seed(args.random_seed)
    train_data = torch.utils.data.DataLoader(Dataset,
                                             batch_size=args.batch_size,
                                             num_workers=args.num_workers,
                                             shuffle=False,
                                             pin_memory=True,
                                             worker_init_fn=seed_worker,
                                             generator=g,
                                             drop_last=True)

    for epoch in range(args.epochs):
        logging.info('Beginning Epoch {:02d}'.format(epoch))
        process(epoch, train_data, args)


if __name__ == '__main__':
    run()
