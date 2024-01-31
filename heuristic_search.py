from time import time

import cv2
import MinkowskiEngine as ME
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from numba import njit
from pytorch3d.ops import sample_farthest_points
from skimage.feature import peak_local_max

from dataset.config import camera, get_camera_intrinsic


def get_scene_points(depth):
    intrinsic = get_camera_intrinsic()
    xmap = np.arange(1280)
    ymap = np.arange(720)
    xmap, ymap = np.meshgrid(xmap, ymap)
    points_z = depth / 1000
    points_x = (xmap - intrinsic[0][2]) * points_z / intrinsic[0][0]
    points_y = (ymap - intrinsic[1][2]) * points_z / intrinsic[1][1]

    cloud = np.stack([points_x, points_y, points_z], axis=-1)
    return cloud


def get_center_fps(args,
                   scene_points,
                   depth,
                   random_grasp_depths,
                   camera_pose,
                   seg_mask,
                   workspace_mask,
                   foregound_sampling=True,
                   outlier=0.0):
    h, w, _ = scene_points.shape
    scene_points = scene_points.reshape(h * w, 3)
    seg_mask = seg_mask.reshape(h * w)
    # trans to world frame
    homo_cloud = torch.cat(
        (scene_points, torch.ones(
            (scene_points.shape[0], 1), device='cuda')), 1)
    cloud_table = torch.mm(homo_cloud, camera_pose.T)
    cloud_table = cloud_table / cloud_table[:, -1:]

    # get workspace pc
    workspace_mask = (workspace_mask == 1) & (depth > 0)
    workspace_mask = workspace_mask.reshape(h * w)
    if foregound_sampling:
        foreground = cloud_table[workspace_mask & (seg_mask > 0)]
    cloud_table = cloud_table[workspace_mask]

    # remove outlier
    if foregound_sampling:
        xmin, ymin, zmin = foreground[:, :3].min(axis=0)[0]
        xmax, ymax, zmax = foreground[:, :3].max(axis=0)[0]
        mask_x = ((cloud_table[:, 0] > xmin - outlier) &
                  (cloud_table[:, 0] < xmax + outlier))
        mask_y = ((cloud_table[:, 1] > ymin - outlier) &
                  (cloud_table[:, 1] < ymax + outlier))
        mask_z = ((cloud_table[:, 2] > zmin - outlier) &
                  (cloud_table[:, 2] < zmax + outlier))
        cloud_table_mask = cloud_table[mask_x & mask_y & mask_z &
                                       (cloud_table[:, 2] > 0.02)]
    else:
        cloud_table_mask = cloud_table[cloud_table[:, 2] > 0.02]

    # sample
    if len(cloud_table_mask) > args.all_points_num:
        idxs = np.random.choice(len(cloud_table_mask),
                                args.all_points_num,
                                replace=False)
        cloud_table_mask = cloud_table_mask[idxs]

    # fps to get centers
    pc_choice, _ = sample_farthest_points(cloud_table_mask[None, :, :3],
                                          K=args.center_num,
                                          lengths=torch.IntTensor(
                                              [len(cloud_table_mask)]).cuda(),
                                          random_start_point=True)
    pc_choice = pc_choice.squeeze()

    pc_choice_homo = torch.cat(
        (pc_choice, torch.ones((args.center_num, 1), device='cuda')), 1)
    pc_choice_camera = torch.mm(pc_choice_homo, torch.linalg.inv(camera_pose).T)
    pc_choice_camera[:, 2] += random_grasp_depths / 1000.0

    # vispc1 = o3d.geometry.PointCloud()
    # vispc1.points = o3d.utility.Vector3dVector(pc_choice_homo[:, :3] + np.array([0, 0, 0.02]))
    # colors = np.concatenate((np.ones((len(pc_choice_camera), 1)), np.zeros((len(pc_choice_camera), 1)), np.zeros((len(pc_choice_camera), 1))), 1)
    # vispc1.colors = o3d.utility.Vector3dVector(colors)
    # vispc2 = o3d.geometry.PointCloud()
    # vispc2.points = o3d.utility.Vector3dVector(cloud_table_mask[:, :3])
    # frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
    #     size=0.05)
    # o3d.visualization.draw_geometries([vispc1, vispc2, frame])

    return pc_choice_camera[:, :3]


def get_center_graspness(args,
                         graspnessnet,
                         scene_points,
                         depth,
                         camera_pose,
                         seg,
                         outlier=0.02):
    # trans to table frame
    h, w, _ = scene_points.shape
    homo_cloud = np.concatenate((scene_points.reshape(
        (h * w, -1)), np.ones((h * w, 1))),
                                axis=1)
    cloud_table = np.dot(camera_pose, homo_cloud.T).T
    cloud_table = cloud_table / cloud_table[:, -1][:, None]
    # remove outlier
    cloud_table = cloud_table[..., :3].reshape((h, w, -1))
    foreground = cloud_table[seg > 0]
    xmin, ymin, zmin = foreground.min(axis=0)
    xmax, ymax, zmax = foreground.max(axis=0)
    mask_x = ((cloud_table[..., 0] > xmin - outlier) &
              (cloud_table[..., 0] < xmax + outlier))
    mask_y = ((cloud_table[..., 1] > ymin - outlier) &
              (cloud_table[..., 1] < ymax + outlier))
    mask_z = ((cloud_table[..., 2] > zmin - outlier) &
              (cloud_table[..., 2] < zmax + outlier))
    workspace_mask = (mask_x & mask_y & mask_z & (depth > 0))
    scene_points = scene_points[workspace_mask]
    # sample
    if len(scene_points) > args.all_points_num:
        idxs = np.random.choice(len(scene_points),
                                args.all_points_num,
                                replace=False)
    else:
        idxs1 = np.arange(len(scene_points))
        idxs2 = np.random.choice(len(scene_points),
                                 args.all_points_num - len(scene_points),
                                 replace=True)
        idxs = np.concatenate([idxs1, idxs2], axis=0)
    scene_points = scene_points[idxs]

    # get graspness and fps
    coordinates_batch, features_batch = ME.utils.sparse_collate(
        [scene_points / 0.005], [np.ones_like(scene_points, dtype=np.float32)])
    coordinates_batch, features_batch, _, quantize2original = ME.utils.sparse_quantize(
        coordinates_batch.float(),  # voxel size
        features_batch.float(),
        return_index=True,
        return_inverse=True)
    end_points = {
        'point_clouds': torch.from_numpy(scene_points[None]).cuda(),
        'coors': coordinates_batch.cuda(),
        'feats': features_batch.cuda(),
        'quantize2original': quantize2original.cuda()
    }
    with torch.no_grad():
        centers = graspnessnet(end_points, center_num=args.center_num)

    # vispc1 = o3d.geometry.PointCloud()
    # vispc1.points = o3d.utility.Vector3dVector(centers[0].cpu().numpy() + np.array([0, 0, -0.02]))
    # colors = np.concatenate((np.zeros((len(centers[0]), 1)), np.zeros((len(centers[0]), 1)), np.ones((len(centers[0]), 1))), 1)
    # vispc1.colors = o3d.utility.Vector3dVector(colors)
    # vispc2 = o3d.geometry.PointCloud()
    # vispc2.points = o3d.utility.Vector3dVector(scene_points[:, :3])
    # frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
    #     size=0.05)
    # o3d.visualization.draw_geometries([vispc1, vispc2, frame])
    return centers


@njit
def select_area(loc_map, top, bottom, left, right, grid_size, overlap):
    center_num = len(top)
    local_areas = np.zeros((center_num, (grid_size + overlap * 2)**2))
    for j in range(center_num):
        # extend to make overlap
        local_area = loc_map[top[j]:bottom[j], left[j]:right[j]]
        local_area = np.ascontiguousarray(local_area).reshape((-1, ))
        local_areas[j, :len(local_area)] = local_area
    return local_areas


def select_2d_center(loc_maps,
                     center_num,
                     reduce='max',
                     use_local_max=False,
                     grid_size=20):
    # deal with validation stage
    if len(loc_maps.shape) == 2:
        loc_maps = loc_maps[None]
    # using torch to downsample
    if not use_local_max and isinstance(loc_maps, np.ndarray):
        loc_maps = torch.from_numpy(loc_maps).cuda()
    batch_size = loc_maps.shape[0]
    center_2ds = []
    if use_local_max:
        for i in range(batch_size):
            loc_map = loc_maps[i]
            local_max = peak_local_max(loc_map,
                                       min_distance=10,
                                       threshold_abs=0,
                                       num_peaks=center_num)
            center_2ds.append(local_max)
    else:
        # using downsampled grid to avoid center too near
        new_size = (loc_maps.shape[1] // grid_size,
                    loc_maps.shape[2] // grid_size)
        # heat_grids = F.interpolate(loc_maps[None],
        #                              size=new_size,
        #                              mode='bilinear').squeeze()
        if reduce == 'avg':
            heat_grids = F.avg_pool2d(loc_maps[None], grid_size).squeeze()
        elif reduce == 'max':
            heat_grids = F.max_pool2d(loc_maps[None], grid_size).squeeze()
        else:
            raise RuntimeError(f'Unrecognized reduce: {reduce}')
        # print('heat_grids', heat_grids.shape)
        heat_grids = heat_grids.view((batch_size, -1))

        # get topk grid point
        for i in range(batch_size):
            local_idx = torch.topk(heat_grids[i], k=center_num, dim=0)[1]
            local_max = np.zeros((len(local_idx), 2), dtype=np.int64)
            local_max[:, 0] = torch.div(local_idx,
                                        new_size[1],
                                        rounding_mode='floor').cpu().numpy()
            local_max[:, 1] = (local_idx % new_size[1]).cpu().numpy()
            # get local max in this grid point
            overlap = 0
            top, bottom = local_max[:, 0] * grid_size - overlap, (
                local_max[:, 0] + 1) * grid_size + overlap
            top, bottom = np.maximum(0,
                                     top), np.minimum(bottom,
                                                      loc_maps.shape[1] - 1)
            left, right = local_max[:, 1] * grid_size - overlap, (
                local_max[:, 1] + 1) * grid_size + overlap
            left, right = np.maximum(0,
                                     left), np.minimum(right,
                                                       loc_maps.shape[2] - 1)
            # using numba to faster get local areas
            local_areas = select_area(loc_maps[i].cpu().numpy(), top, bottom,
                                      left, right, grid_size, overlap)
            # print('local_areas', local_areas.shape)
            local_areas = torch.from_numpy(local_areas).float().cuda()
            # batch calculate
            grid_idxs = torch.argmax(local_areas, dim=1).cpu().numpy()
            local_max[:, 0] = top + grid_idxs // (right - left)
            local_max[:, 1] = left + grid_idxs % (right - left)
            center_2ds.append(local_max)
    return center_2ds


def get_scene_points(depth):
    intrinsic = get_camera_intrinsic()
    xmap = np.arange(1280)
    ymap = np.arange(720)
    xmap, ymap = np.meshgrid(xmap, ymap)
    points_z = depth / 1000
    points_x = (xmap - intrinsic[0][2]) * points_z / intrinsic[0][0]
    points_y = (ymap - intrinsic[1][2]) * points_z / intrinsic[1][1]

    cloud = np.stack([points_x, points_y, points_z], axis=-1)
    return cloud


def get_init_2d_center(row_split_num, col_split_num, workspace):
    init_row = np.linspace(workspace[0], workspace[2], row_split_num + 1)[:-1]
    init_col = np.linspace(workspace[1], workspace[3], col_split_num + 1)[:-1]
    init_interval_row = init_row[1] - init_row[0]
    init_interval_col = init_col[1] - init_col[0]
    init_row += init_interval_row // 2
    init_col += init_interval_col // 2
    init_center = np.stack(np.meshgrid(init_col, init_row),
                           0).T.reshape(-1, 2).astype(np.int64)
    return init_center, (init_interval_row, init_interval_col)


def get_refined_2d_center(
    rgb,
    upsize,
    topk_index,
    init_interval,
    zoom_factor,
    workspace_coord,
    refined_centers_all,
    center_num,
    grasp_nms=15,
    vis=False,
):
    refined_centers = np.ones((0, 2), dtype='int')
    idx_centers = []

    for idx in topk_index:
        if len(refined_centers) >= center_num:
            break
        row = idx % upsize
        col = idx // upsize
        center_row = np.clip(
            workspace_coord[1] // 2 + row * (init_interval[0] / zoom_factor[0]),
            0, 359)
        center_col = np.clip(
            workspace_coord[0] // 2 + col * (init_interval[1] / zoom_factor[1]),
            0, 639)
        choice_center = np.array([center_col, center_row])[None,
                                                           ...].astype('int')

        center_dis = np.sqrt(
            np.sum(np.square(refined_centers_all - choice_center), axis=1))
        mask = center_dis < grasp_nms
        isnew = not mask.any()
        if isnew:
            refined_centers = np.concatenate((refined_centers, choice_center),
                                             axis=0)
            refined_centers_all = np.concatenate(
                (refined_centers_all, choice_center), axis=0)
            idx_centers.append(idx)

    if vis:
        for point in refined_centers:
            cv2.circle(rgb, point, 4, (255, 0, 0), 2)
        cv2.namedWindow('image')
        cv2.imshow('image', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)  #
        cv2.destroyAllWindows()

    return refined_centers, idx_centers, refined_centers_all


@njit
def refined_center_nms(cur_heatmap_row, centers, init_interval, zoom_factor,
                       workspace, refined_centers_all, center_num, grasp_nms):
    # get center 1-d idxs (row first, w x h for our center)
    idx_centers = centers[:, 1] * cur_heatmap_row + centers[:, 0]
    # convert back to ori image
    center_row = np.clip(
        workspace[0] + init_interval[0] // 2 + centers[:, 0] *
        (init_interval[0] / zoom_factor), 0, 359)
    center_col = np.clip(
        workspace[1] + init_interval[1] // 2 + centers[:, 1] *
        (init_interval[1] / zoom_factor), 0, 639)
    refined_centers = np.stack((center_col, center_row),
                               axis=1).astype(np.int64)
    refined_centers_nms = np.zeros((0, 2), dtype=np.int64)

    idx_centers_nms = []
    for i in range(len(refined_centers)):
        if len(refined_centers_nms) >= center_num:
            break
        cur_center = np.expand_dims(refined_centers[i], 0)
        center_dis = np.sqrt(
            np.sum(np.square(refined_centers_all - cur_center), axis=1))
        mask = center_dis < grasp_nms
        isnew = not mask.any()
        if isnew:
            refined_centers_nms = np.concatenate(
                (refined_centers_nms, cur_center), axis=0)
            refined_centers_all = np.concatenate(
                (refined_centers_all, cur_center), axis=0)
            idx_centers_nms.append(idx_centers[i])
    return refined_centers_nms, idx_centers_nms, refined_centers_all
