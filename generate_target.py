import numpy as np
from customgraspnetAPI import GraspNet

scene_path = '/ssd1/grasp_group/graspnet'
camera = 'realsense'

if __name__ == '__main__':
    np.random.seed(2)
    graspnet = GraspNet(scene_path, camera=camera, split='test')
    targets = []
    for i in range(90):
        cur_ids = graspnet.getObjIds(100 + i)
        idx = np.random.choice(cur_ids, 256, replace=True)
        targets.append(idx)
    targets = np.array(targets)
    print(targets.shape)
    print(targets)
    np.save('target_ids.npy', targets + 1)
