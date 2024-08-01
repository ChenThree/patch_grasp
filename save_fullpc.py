import multiprocessing
import os
import random
from multiprocessing import Pool

import cv2
import numpy as np
import open3d as o3d
import torch
from matplotlib import pyplot as plt
from pytorch3d.ops import sample_farthest_points
from tqdm import tqdm

from customgraspnetAPI import GraspNet
from dataset.config import get_camera_intrinsic

graspnet_root = '/ssd1/grasp_group/graspnet'  # ROOT PATH FOR GRASPNET
output_path = '/data/grasp_group/graspnet_fullpc_singleview_kinect'
camera = 'kinect'
dataset = GraspNet(graspnet_root, camera=camera, split='train')

skip = True
sceneIds = list(range(184, 190))
annIds = range(0, 256)

if not os.path.exists(output_path):
    os.makedirs(output_path)


def pc_to_depth(pc, extrinsic, width=1280, height=720, padding=10):
    # use open3d to process
    intrinsic = get_camera_intrinsic(camera)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc.astype(np.float32))
    # project to image plane
    pcd = o3d.t.geometry.PointCloud.from_legacy(pcd)
    depth = pcd.project_to_depth_image(width,
                                       height,
                                       intrinsic,
                                       extrinsic,
                                       depth_scale=1000,
                                       depth_max=5000)
    depth = np.array(depth.to_legacy())
    # fill hole
    # filled_depth = cv2.inpaint(depth, (depth == 0).astype(np.uint8), 4, cv2.INPAINT_TELEA)
    filled_depth = depth.copy()
    ref_depth = np.pad(depth, padding)
    patch_size = 20
    for i in range(height // patch_size):
        for j in range(width // patch_size):
            cur_depth = depth[i * patch_size:(i + 1) * patch_size,
                              j * patch_size:(j + 1) * patch_size]
            cur_ref_depth = ref_depth[i * patch_size:(i + 1) * patch_size +
                                      2 * padding,
                                      j * patch_size:(j + 1) * patch_size +
                                      2 * padding]
            cur_filled_depth = cur_depth.copy()
            pos = np.stack(np.nonzero(cur_depth == 0), 1)  # N, 2
            valid_pos = np.stack(np.nonzero(cur_ref_depth != 0), 1)  # M, 2
            valid_pos -= padding
            if len(valid_pos) == 0 or len(pos) == 0:
                continue
            dis = -2 * pos @ valid_pos.T  # N, M
            dis += (valid_pos**2).sum(1)[None]  # 1, M
            dis += (pos**2).sum(1)[:, None]  # N, 1
            idx = dis.argmin(1)  # N
            nearest_pos = valid_pos[idx] + padding
            cur_filled_depth[pos[:, 0],
                             pos[:, 1]] = cur_ref_depth[nearest_pos[:, 0],
                                                        nearest_pos[:, 1]]
            filled_depth[i * patch_size:(i + 1) * patch_size,
                         j * patch_size:(j + 1) * patch_size] = cur_filled_depth
    return depth, filled_depth


def run(sceneIds, annIds):
    for scene in sceneIds:
        print(f'scene {scene}')
        # load camera pose
        camera_poses = np.load(
            os.path.join(graspnet_root, 'scenes', 'scene_%04d' % scene, camera,
                         'camera_poses.npy'))
        align_mat = np.load(
            os.path.join(graspnet_root, 'scenes', 'scene_%04d' % scene, camera,
                         'cam0_wrt_table.npy'))

        # get scene pc by models
        scenePCD = dataset.loadSceneModel(sceneId=scene,
                                          camera=camera,
                                          annId=0,
                                          align=True)
        single_object_sample_num = 200000
        sample_num = 200000
        pc = np.zeros((0, 3))
        for i, pcd in enumerate(scenePCD):
            cur_points = np.array(pcd.points)
            if len(cur_points) > single_object_sample_num:
                idxs = random.sample(range(len(cur_points)),
                                     single_object_sample_num)
                cur_points = cur_points[idxs]
            pc = np.concatenate([pc, cur_points])

        # concat table
        x = np.linspace(-0.8, 0.8, 800)
        y = np.linspace(-1.0, 0.2, 600)
        x, y = np.meshgrid(x, y)
        x, y = x.reshape(-1), y.reshape(-1)
        table_points = np.vstack([x, y]).T
        table_points = np.concatenate(
            [table_points, np.zeros((len(table_points), 1))], 1)
        table_points += np.random.randn(*table_points.shape) * 5e-4
        pc = np.concatenate([pc, table_points])

        for ann in annIds:
            print('scene', scene, 'ann', ann)
            scene_path = f'{output_path}/scene_{scene}/'
            if not os.path.exists(scene_path):
                os.makedirs(scene_path)
            file_path = scene_path + f'depth_{ann}.png'
            # skip existing files
            if skip and os.path.exists(file_path):
                continue
            else:
                # get current camera pose
                camera_pose = camera_poses[ann]
                camera_pose = np.matmul(align_mat, camera_pose)
                # remove invisible points
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pc.astype(np.float32))
                radius = 1000
                _, pt_map = pcd.hidden_point_removal(camera_pose[:3, 3], radius)
                pcd_world = pcd.select_by_index(pt_map)
                pc_world = np.array(pcd_world.points, dtype=np.float32)
                # print(pc_world.shape)
                # o3d.visualization.draw_geometries([pcd])
                # o3d.visualization.draw_geometries([pcd_world])

                # convert to depth
                depth, filled_depth = pc_to_depth(pc_world,
                                                  np.linalg.inv(camera_pose))
                # plt.subplot(121)
                # plt.imshow(depth)
                # plt.subplot(122)
                # plt.imshow(filled_depth)
                # plt.show()
                cv2.imwrite(file_path, filled_depth.astype(np.uint16))
                continue

                # fps
                pc_world = torch.from_numpy(pc_world).to(device='cuda',
                                                         dtype=torch.float32)
                pc_world = pc_world[None]
                print(pc_world.shape)
                pc_world, _ = sample_farthest_points(pc_world,
                                                     K=sample_num,
                                                     random_start_point=False)
                pc_world = pc_world.cpu().numpy().squeeze()

                np.save(file_path, pc_world)

                # geometries = []
                # geometries.append(
                #     dataset.loadScenePointCloud(sceneId=scene,
                #                                 annId=ann,
                #                                 camera=camera))
                # cloud_scenepoints = o3d.geometry.PointCloud()
                # cloud_scenepoints.points = o3d.utility.Vector3dVector(pc_world[0])
                # geometries.append(cloud_scenepoints)
                # frame = o3d.geometry.TriangleMesh.create_coordinate_frame(0.1)
                # o3d.visualization.draw_geometries([*geometries, frame])


if __name__ == '__main__':
    print('len ==', len(sceneIds))
    multiprocessing.set_start_method('forkserver', force=True)
    # run(sceneIds)
    num_cpu = 6
    with Pool(num_cpu) as pool:
        for scene_id in sceneIds:
            pool.apply_async(run, [[scene_id], annIds])
        pool.close()
        pool.join()

    # for scene_id in sceneIds:
    #     run([scene_id], annIds)
