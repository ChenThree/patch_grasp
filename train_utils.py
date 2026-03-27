import argparse
import datetime
import json
import logging
import os
import random
import sys

import numpy as np
import tensorboardX
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
from matplotlib import pyplot as plt
from torchsummary import summary

# Global rank for logging control
_dist_rank = 0
_dist_world_size = 1


def set_dist_rank(rank, world_size):
    """Set distributed rank and world size for logging control."""
    global _dist_rank, _dist_world_size
    _dist_rank = rank
    _dist_world_size = world_size


def get_rank():
    """Get current process rank."""
    return _dist_rank


def is_main_process():
    """Check if current process is the main process (rank 0)."""
    return _dist_rank == 0


def rank0_log(message, level=logging.INFO):
    """Log message only on main process (rank 0).

    Args:
        message: Log message
        level: Logging level (default: INFO)
    """
    if is_main_process():
        logging.log(level, message)


from customgraspnetAPI import Grasp, GraspGroup, GraspNetEval
from dataset.collision_detector import ModelFreeCollisionDetector
from dataset.config import get_camera_intrinsic
from dataset.evaluation import anchor_output_process
from models.losses import compute_theta_width_loss

eval_scale = np.linspace(0.2, 1, 5)


def get_rank():
    """Get current process rank from environment variable.

    Returns:
        int: Current rank (0 if not in distributed mode)
    """
    return int(os.environ.get('RANK', 0))


def is_main_process():
    """Check if current process is the main process (rank 0).

    Returns:
        bool: True if rank 0, False otherwise
    """
    return get_rank() == 0


def log_acc_str(name, T, F):
    T, F = int(T), int(F)
    if T + F == 0:
        return f'{name} 0/0 = 0'
    return f'{name} {T}/{T + F} = {T / (T + F):.3f}'


def parse_args():
    parser = argparse.ArgumentParser(description='Train network')
    # torch ddp - auto-detect from torchrun environment variables
    parser.add_argument('--world-size',
                        type=int,
                        default=int(os.environ.get('WORLD_SIZE', 1)),
                        help='torch ddp process count (auto-detected from env)')
    parser.add_argument('--rank',
                        type=int,
                        default=int(os.environ.get('RANK', 0)),
                        help='process rank for ddp (auto-detected from env)')
    parser.add_argument('--local-rank',
                        type=int,
                        default=int(os.environ.get('LOCAL_RANK', 0)),
                        help='local rank for ddp (auto-detected from env)')
    # shell script path for saving to log
    parser.add_argument(
        '--shell-script',
        type=str,
        default=None,
        help=
        'Path to the shell script used for training (for saving to log folder)')

    # 2d net
    parser.add_argument('--hggd-mode',
                        type=str,
                        default='50',
                        help='HGGD network backbone mode')
    parser.add_argument('--input-h',
                        type=int,
                        default=360,
                        help='Input image size for the network')
    parser.add_argument('--input-w',
                        type=int,
                        default=640,
                        help='Input image size for the network')
    parser.add_argument('--ratio',
                        type=int,
                        default=8,
                        help='Down sample ratio')
    parser.add_argument('--anchor-w-hggd',
                        type=float,
                        default=0.06,
                        help='The default width (in meter) of the anchor boxes')
    parser.add_argument('--grid-size',
                        type=float,
                        default=0.01,
                        help='2D center select grid size (in meter)')
    parser.add_argument('--use-local-max',
                        action='store_true',
                        help='Whether use local max to detect 2d grasp')
    parser.add_argument('--sigma',
                        type=int,
                        default=10,
                        help='Gaussian kernel sigma')
    parser.add_argument(
        '--min-dis',
        type=float,
        default=0.01,
        help='Gaussian kernel min dis in label heatmap (in meter)')

    # net
    parser.add_argument('--mode',
                        type=str,
                        default='pointmlp',
                        help='Network backbone mode')
    parser.add_argument('--model-type',
                        type=str,
                        default='small',
                        help='Network backbone size')
    parser.add_argument('--use-info',
                        action='store_true',
                        help='wheter use patch-pc to train')
    parser.add_argument('--use-vanilla-coord',
                        action='store_true',
                        help='wheter use vanilla xy grid to train')
    parser.add_argument('--use-grl',
                        action='store_true',
                        help='wheter use domain adaptation to train')
    parser.add_argument('--xyz-mode',
                        type=str,
                        default=None,
                        help='Network xyz infomation conat mode')
    parser.add_argument('--embed-dim',
                        type=int,
                        default=256,
                        help='Network embed dim')

    # pc
    parser.add_argument('--all-points-num',
                        type=int,
                        default=25600,
                        help='downsample scene points')
    parser.add_argument('--group-num',
                        type=int,
                        default=512,
                        help='point num around one center of ball query')

    # Patch
    parser.add_argument('--patch-size',
                        type=int,
                        default=64,
                        help='local patch grid size')
    parser.add_argument('--alpha',
                        type=float,
                        default=0.02,
                        help='grasp center crop range')

    # dataset
    parser.add_argument('--scene-l',
                        type=int,
                        default=0,
                        help='Scene id left range')
    parser.add_argument('--scene-r',
                        type=int,
                        default=100,
                        help='Scene id right range')
    parser.add_argument('--scene-interval',
                        type=int,
                        default=1,
                        help='Scene sampling interval for data efficiency eval')
    parser.add_argument('--view-interval',
                        type=int,
                        default=1,
                        help='View sampling interval for data efficiency eval')
    parser.add_argument('--dataset-path',
                        type=str,
                        default='/data1/robotics/6dto2drefine_realsense_dense',
                        help='Path to grasp dataset')
    parser.add_argument('--scene-path',
                        type=str,
                        default='/data1/robotics/graspnet',
                        help='Path to scene dataset')
    parser.add_argument('--gtdepth-path',
                        type=str,
                        default='/data1/robotics/graspnet_fullpc/',
                        help='Path to gtdepth dataset')
    parser.add_argument('--fullpc-path',
                        type=str,
                        default='/data1/robotics/graspnet_fullpc/',
                        help='Path to fullpc dataset')
    parser.add_argument('--local-data-path',
                        type=str,
                        default='/data1/robotics/local_data',
                        help='Path to local data dataset')
    parser.add_argument('--checkpoint',
                        type=str,
                        default=None,
                        help='Checkpoint path to load')
    parser.add_argument('--hggd-checkpoint',
                        type=str,
                        default=None,
                        help='HGGD checkpoint path to load')
    parser.add_argument('--resume',
                        type=str,
                        default=None,
                        help='Resume checkpoint path to load')
    parser.add_argument('--num-workers',
                        type=int,
                        default=4,
                        help='Dataset workers')

    # centers
    parser.add_argument(
        '--center-num',
        type=int,
        default=128,
        help='choose how many centers from 2d predicted heatmap')
    parser.add_argument('--theta-k-cls',
                        type=int,
                        default=6,
                        help='anchor num for theta')
    parser.add_argument('--anchor-num',
                        type=int,
                        default=7,
                        help='anchor num for gamma and beta')
    parser.add_argument('--local-grasp-num',
                        type=int,
                        default=5000,
                        help='number of local grasps in local pointcloud')
    parser.add_argument(
        '--anchor-k',
        type=int,
        default=6,
        help='The number of oriented anchor boxes with different angles')
    parser.add_argument('--anchor-w',
                        type=float,
                        default=100.0,
                        help='The default width of the local width pred')
    parser.add_argument('--anchor-z',
                        type=float,
                        default=20.0,
                        help='The default z of the grasp depth')
    parser.add_argument('--grasp-count',
                        type=int,
                        default=1000,
                        help='The default grasp count of one image')
    parser.add_argument('--offset-coef',
                        type=float,
                        default=1,
                        help='loss coef for grasp 3d offset')

    # training
    parser.add_argument('--camera',
                        type=str,
                        default='realsense',
                        help='Training and validation camera')
    parser.add_argument('--use-fullpc',
                        action='store_true',
                        help='wheter use full-pc to train')
    parser.add_argument('--use-patchpc',
                        action='store_true',
                        help='wheter use patch-pc to train')
    parser.add_argument('--collision-detect',
                        action='store_true',
                        help='wheter use collision detection')
    parser.add_argument('--patch-only',
                        action='store_true',
                        help='wheter use only local patches to train')
    parser.add_argument('--adaptive-patch',
                        action='store_true',
                        help='whether to use adaptive local patch grid size')
    parser.add_argument(
        '--anchor-shift',
        action='store_true',
        help='whether to use anchor shifting to get nonuniform anchors')
    parser.add_argument(
        '--anchor-upsample',
        action='store_true',
        help='whether to use anchor upsample to get coarse2fine anchors')
    parser.add_argument(
        '--norm-space',
        action='store_true',
        help='whether to use normalized space to get grasp width')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs',
                        type=int,
                        default=20,
                        help='Training epochs')
    parser.add_argument('--lr', type=float, default=3e-3, help='Learning rate')
    parser.add_argument(
        '--optim',
        type=str,
        default='adam',
        help='Optmizer for the training. (adam or adamw or SGD)')
    parser.add_argument(
        '--step-cnt',
        type=int,
        default=1,
        help='Network batch step cnt (batch_size * step_cnt == real_batch_size)'
    )
    parser.add_argument('--noise', type=float, default=0.0, help='Depth noise')
    parser.add_argument('--aug-theta',
                        action='store_true',
                        help='whether to random rotate patch in theta angle')
    parser.add_argument('--aug-scale',
                        action='store_true',
                        help='whether to random scale patch in anchor_w')

    # grasp detection
    parser.add_argument('--local-k',
                        type=int,
                        default=10,
                        help='Local anchor top-k selection')
    parser.add_argument('--heatmap-thres',
                        type=float,
                        default=0.0,
                        help='2D grasp generation heatmap_thres')
    parser.add_argument('--local-thres',
                        type=float,
                        default=0.0,
                        help='6D grasp generation local multi_cls score thres')

    # Logging etc.
    parser.add_argument('--description',
                        type=str,
                        default='',
                        help='Training description')
    parser.add_argument('--save-freq',
                        type=int,
                        default=5,
                        help='Model save frequency')
    parser.add_argument('--logdir',
                        type=str,
                        default='./logs/',
                        help='Log directory')
    parser.add_argument('--random-seed',
                        type=int,
                        default=123,
                        help='Random seed')

    # DETR-specific arguments
    parser.add_argument('--use-detr',
                        action='store_true',
                        help='Use DETR-style grasp prediction head')
    parser.add_argument(
        '--timing',
        action='store_true',
        help='Enable detailed timing statistics for training steps')
    parser.add_argument('--fusion-type',
                        type=str,
                        default='hyper_gmlp',
                        choices=['hyper_gmlp', 'perceiver', 'gated', 'none'],
                        help='Fusion type for grasp net (none=single-stream)')
    parser.add_argument('--detr-num-queries',
                        type=int,
                        default=32,
                        help='Number of queries for DETR head')
    parser.add_argument('--detr-group-size',
                        type=int,
                        default=4,
                        help='Group size for Group DETR')
    parser.add_argument('--weight-decay',
                        type=float,
                        default=1e-4,
                        help='Weight decay for AdamW optimizer')

    # Point-NN specific arguments (for train_nn.py)
    # These have default values so they don't affect train.py
    parser.add_argument(
        '--memory-bank-size',
        type=int,
        default=50000,
        help='Maximum size of feature memory bank (Point-NN only)')
    parser.add_argument(
        '--top-k-prototypes',
        type=int,
        default=50,
        help='Number of top-k prototypes for soft regression (Point-NN only)')
    parser.add_argument(
        '--prototype-temp',
        type=float,
        default=0.1,
        help='Temperature for prototype similarity (Point-NN only)')
    parser.add_argument(
        '--use-prototype',
        action='store_true',
        help=
        'Use prototype-based soft regression during inference (Point-NN only)')
    parser.add_argument(
        '--use-mlp-heads',
        action='store_true',
        help='Use MLP heads instead of simple linear layers (Point-NN only)')

    args = parser.parse_args()

    # camera-invariant args for hggd
    # assume z == 0.4 m
    z = 0.4
    fx = get_camera_intrinsic(args.hggd_checkpoint.split('_')[-1])[0, 0]
    scale_x = 1280 // args.input_w
    args.anchor_w_hggd = np.ceil(args.anchor_w_hggd * fx / z / scale_x)
    args.grid_size = np.ceil(args.grid_size * fx / z / scale_x)
    args.min_dis = np.ceil(args.min_dis * fx / z / scale_x)
    # adjust to mask, w % 5 == 0, grid_size is int
    args.grid_size = int(args.grid_size)
    args.min_dis = int(args.min_dis)
    args.anchor_w_hggd = (args.anchor_w_hggd // 5 + 1) * 5
    print(args.grid_size, args.min_dis, args.anchor_w_hggd)
    return args


def prepare_torch(args):
    # multiprocess
    # mp.set_start_method('forkserver')
    # torch.multiprocessing.set_start_method('spawn')
    # set torch and gpu setting
    np.set_printoptions(precision=4, suppress=True)
    torch.set_printoptions(precision=4, sci_mode=False)
    torch.set_num_threads(8)
    if torch.cuda.is_available():
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = False
    else:
        raise RuntimeError('CUDA not available')

    # random seed
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)


def prepare_logger(args, mode='train'):
    # Set-up output directories
    # Only rank 0 generates timestamp to ensure all ranks use the same folder
    if is_main_process():
        net_desc = datetime.datetime.now().strftime('%y%m%d_%H%M%S')
        net_desc = net_desc + '_' + args.description
        if mode == 'test':
            net_desc = 'test' + net_desc
        save_folder = os.path.join(args.logdir, net_desc)
        # Create directory only on rank 0
        if not os.path.exists(save_folder):
            os.makedirs(save_folder, exist_ok=True)
    else:
        # Other ranks will get the path from broadcast
        save_folder = None

    # Broadcast save_folder from rank 0 to all ranks
    if dist.is_initialized():
        # Convert to list for broadcast
        if is_main_process():
            folder_list = [save_folder]
        else:
            folder_list = [None]
        dist.broadcast_object_list(folder_list, src=0)
        save_folder = folder_list[0]

    # Only rank 0 initializes tensorboard and saves files
    if is_main_process():
        tb = tensorboardX.SummaryWriter(save_folder)

        # Save commandline args
        if args is not None:
            params_path = os.path.join(save_folder, 'commandline_args.json')
            with open(params_path, 'w') as f:
                json.dump(vars(args), f)

            # Save shell script if provided
            if args.shell_script is not None and os.path.exists(
                    args.shell_script):
                import shutil
                script_name = os.path.basename(args.shell_script)
                script_save_path = os.path.join(save_folder, script_name)
                shutil.copy2(args.shell_script, script_save_path)

        # Initialize logging to file (only rank 0)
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
        formatter = logging.Formatter(
            '%(name)-12s: %(levelname)-8s %(message)s')
        console.setFormatter(formatter)
        # add the handler to the root logger
        logging.getLogger('').addHandler(console)

        if args.shell_script is not None and os.path.exists(args.shell_script):
            logging.info(f'Saved shell script to {script_save_path}')
    else:
        # Other ranks: disable logging to file, only console
        logging.root.handlers = []
        logging.basicConfig(level=logging.WARNING,
                            format='%(name)-12s: %(levelname)-8s %(message)s')
        tb = None

    return tb, save_folder


def get_optimizer(args, params):
    # get optimizer
    if args.optim.lower() == 'adam':
        optimizer = optim.Adam(params, lr=args.lr)
    elif args.optim.lower() == 'adamw':
        optimizer = optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    elif args.optim.lower() == 'sgd':
        optimizer = optim.SGD(params,
                              lr=args.lr,
                              momentum=0.9,
                              weight_decay=2e-4)
    else:
        raise NotImplementedError('Optimizer {} is not implemented'.format(
            args.optim))
    return optimizer


def print_model(args, input_channels, model, save_folder):
    summary(model, (input_channels, args.input_w, args.input_h), device='cpu')
    with open(os.path.join(save_folder, 'arch.txt'), 'w') as f:
        sys.stdout = f
        summary(model, (input_channels, args.input_w, args.input_h),
                device='cpu')
        sys.stdout = sys.__stdout__


def log_match_result(results, dis_criterion, rot_criterion):
    for scale_factor in eval_scale:
        # get threshold from criterion and factor
        thre_dis = dis_criterion * scale_factor
        thre_rot = rot_criterion * scale_factor

        t_trans, f_trans = results[f'trans_{thre_dis}']
        t_rot, f_rot = results[f'rot_{thre_rot}']
        t_grasp, f_grasp = results[f'grasp_{scale_factor}']

        t_str = log_acc_str(f'trans_{thre_dis:.2f}', t_trans, f_trans)
        r_str = log_acc_str(f'rot_{thre_rot:.2f}', t_rot, f_rot)
        g_str = log_acc_str(f'grasp_{scale_factor:.2f}', t_grasp, f_grasp)

        logging.info(f'{t_str}  {r_str}  {g_str}')


def log_and_save(args,
                 tb,
                 results,
                 epoch,
                 anchornet,
                 localnet,
                 optimizer,
                 anchors,
                 save_folder,
                 mode='regnet'):
    # Log validation results to tensorbaord
    # loss
    tb.add_scalar('val_loss/loss', results['loss'], epoch)
    tb.add_scalar('val_loss/theta_loss', results['theta_loss'], epoch)
    for n, l in results['losses'].items():
        tb.add_scalar('val_loss/' + n, l, epoch)

    logging.info('Validation Loss:')
    logging.info(f'test loss: {results["loss"]:.3f}')
    logging.info(f'theta loss: {results["theta_loss"]:.3f}')
    if 'cls_loss' in results['losses']:
        logging.info(
            f'reg: {results["losses"]["reg_loss"]:.3f}, cls: {results["losses"]["cls_loss"]:.3f}'
        )
        logging.info(f'width: {results["losses"]["width_loss"]:.3f}')
    tb.add_scalar('val_loss/multi_cls_loss', results['multi_cls_loss'], epoch)
    tb.add_scalar('val_loss/offset_loss', results['offset_loss'], epoch)
    logging.info(f'multicls_loss: {results["multi_cls_loss"]:.3f}')
    logging.info(f'offset_loss: {results["offset_loss"]:.3f}')

    # coverage
    cover_cnt = results['cover_cnt']
    label_cnt = results['label_cnt']
    tb.add_scalar('coverage', cover_cnt / label_cnt, epoch)
    logging.info(
        f'coverage rate: {cover_cnt} / {label_cnt} = {cover_cnt / label_cnt:.3f}'
    )

    # 2d iou
    if results['total'] > 0:
        iou = results['correct'] / results['total']
        tb.add_scalar('IOU', iou, epoch)
        logging.info(f'2d iou: {iou:.2f}')

    # regnet validation
    if mode == 'regnet':
        view_num = results['grasp_nocoll_view_num']
        vgr = results['vgr']
        score = results['score']
        if view_num > 0:
            tb.add_scalar('collision_free_ratio', vgr / view_num, epoch)
            tb.add_scalar('score', score / view_num, epoch)

            logging.info('REGNet validation:')
            logging.info(f'vgr: {vgr} / {view_num} = {vgr / view_num:.3f}')
            logging.info(
                f'score: {score:.3f} / {view_num} = {score / view_num:.3f}')
        else:
            logging.info('No collision-free grasp')
    elif mode == 'graspnet':
        logging.info('please run test_graspnet.py for graspnet result')

    # Save best performing network
    if epoch % args.save_freq == 0 and optimizer is not None:
        if mode == 'regnet':
            torch.save(
                {
                    'anchor': anchornet.module.state_dict(),
                    'local': localnet.module.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'gamma': anchors['gamma'],
                    'beta': anchors['beta']
                },
                os.path.join(
                    save_folder,
                    f'epoch_{epoch}_score_{score / view_num:.3f}_cover_{cover_cnt / label_cnt:.3f}'
                ))
        elif mode == 'graspnet':
            t_grasp, f_grasp = results['grasp_0.2']
            acc = t_grasp / (t_grasp + f_grasp)
            tb.add_scalar('score', acc, epoch)
            torch.save(
                {
                    'anchor': anchornet.module.state_dict(),
                    'local': localnet.module.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'gamma': anchors['gamma'],
                    'beta': anchors['beta']
                },
                os.path.join(
                    save_folder,
                    f'epoch_{epoch}_acc_{acc:.3f}_cover_{cover_cnt / label_cnt:.3f}'
                ))


def log_test_result(args, results, epoch, mode='regnet'):
    # Log validation results to tensorbaord
    # loss
    logging.info('Test Loss:')
    logging.info(f'test loss: {results["loss"]:.3f}')
    logging.info(f'anchor loss: {results["theta_loss"]:.3f}')
    logging.info(
        f'reg: {results["losses"]["reg_loss"]:.3f}, cls: {results["losses"]["cls_loss"]:.3f}'
    )
    logging.info(f'multicls_loss: {results["multi_cls_loss"]:.3f}')

    # coverage
    cover_cnt = results['cover_cnt']
    label_cnt = results['label_cnt']
    logging.info(
        f'coverage rate: {cover_cnt} / {label_cnt} = {cover_cnt / label_cnt:.3f}'
    )

    # 2d iou
    iou = results['correct'] / (results['correct'] + results['failed'])
    logging.info(f'2d iou: {iou:.2f}')

    # regnet validation
    if mode == 'regnet':
        view_num = results['grasp_nocoll_view_num']
        vgr = results['vgr']
        score = results['score']
        if view_num > 0:
            logging.info('REGNet validation:')
            logging.info(f'vgr: {vgr} / {view_num} = {vgr / view_num:.3f}')
            logging.info(
                f'score: {score:.3f} / {view_num} = {score / view_num:.3f}')
        else:
            logging.info('No collision-free grasp')
    elif mode == 'graspnet':
        logging.info('please run test_graspnet.py for graspnet result')


def log_theta_loss(epoch, batch_idx, loss, theta_loss, theta_losses, batch_cnt):
    logging.info('Epoch: {}, Batch: {}, total_loss: {:0.4f}'.format(
        epoch, batch_idx, loss / batch_cnt))
    logging.info('theta_loss: {:0.4f}'.format(theta_loss / batch_cnt))
    logging.info(
        'reg_loss: {:0.4f}, cls_loss: {:0.4f}, width_loss: {:0.4f}'.format(
            theta_losses['reg_loss'] / batch_cnt,
            theta_losses['cls_loss'] / batch_cnt,
            theta_losses['width_loss'] / batch_cnt))


def dump_grasp(epoch, batch_idx, pred_gg, scene_list, dump_dir='./pred'):
    gg = GraspGroup()
    for g in pred_gg:
        g = Grasp(1, g.width, 0.02, 0.02, g.rotation.reshape(9, ),
                  g.translation, -1)
        gg.add(g)

    # save grasps
    save_dir = os.path.join(dump_dir, f'epoch_{epoch}')
    save_dir = os.path.join(save_dir, scene_list[batch_idx])
    save_dir = os.path.join(save_dir, 'realsense')
    save_path = os.path.join(save_dir, str(batch_idx % 256).zfill(4) + '.npy')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    gg.save_npy(save_path)
