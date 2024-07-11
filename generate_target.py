import numpy as np
import torch
import random
from tqdm import tqdm
from customgraspnetAPI import GraspNet
from dataset.config import camera

scene_path = '/ssd1/grasp_group/graspnet'

if __name__ == '__main__':
    np.random.seed(2)
    graspnet = GraspNet(scene_path, camera=camera, split='all')
    targets = []
    for sceneid in tqdm(range(190), ncols=60):
        cur_objs = graspnet.getObjIds(sceneid)
        cur_idxs = []
        # check valid mask
        for annoid in range(256):
            depth_mask = graspnet.loadDepth(sceneId=sceneid,
                                            camera=camera,
                                            annId=annoid)
            depth_mask = torch.from_numpy(depth_mask.astype(np.int32)).cuda()
            depth_mask = depth_mask > 0
            seg_mask = graspnet.loadMask(sceneId=sceneid,
                                         camera=camera,
                                         annId=annoid)
            seg_mask = torch.from_numpy(seg_mask).cuda()
            valid_objs = []
            for obj in cur_objs:
                if torch.logical_and(depth_mask,
                                     seg_mask == obj + 1).sum() > 128:
                    valid_objs.append(obj)
            # print(len(cur_objs), len(valid_objs))
            idx = random.sample(range(len(valid_objs)), 1)
            cur_idxs.append(valid_objs[idx[0]])
        # print(cur_idxs)
        targets.append(cur_idxs)
    targets = np.array(targets)
    print(targets.shape)
    print(targets)
    np.save(f'target_ids_{camera}.npy', targets + 1)
