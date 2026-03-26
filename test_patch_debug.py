"""Debug script to find differences between implementations."""

import numpy as np
import torch
import torch.nn.functional as F

from dataset.config import get_camera_intrinsic
from dataset.utils import extract_local_patches


def original_extract_patches(rgbd,
                             centers,
                             patch_size,
                             input_w,
                             input_h,
                             adaptive_patch=False,
                             anchor_w=0.1,
                             camera='realsense',
                             centers_depth=None):
    """Original implementation from train.py."""
    device = rgbd.device

    _, w, h = rgbd.shape

    # Create standard grid
    x = torch.linspace(0, 1, patch_size, device=device, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(x, x)
    grid_idxs = torch.stack([grid_x, grid_y], -1) - 0.5

    # Move to corresponding centers
    ratio = w / input_w
    centers_t = ratio * torch.from_numpy(centers).cuda()

    # Calculate grid pos in original image
    grid_idxs = grid_idxs[None].expand(len(centers_t), -1, -1, -1)

    if adaptive_patch:
        intrinsics = get_camera_intrinsic(camera)
        fx = intrinsics[0, 0]
        radius = torch.full((len(centers_t), ), anchor_w, device=device)
        radius *= 2 * fx / centers_depth
        grid_idxs = grid_idxs * radius[:, None, None, None]
    else:
        grid_idxs = grid_idxs * patch_size * ratio

    # Move to corresponding centers
    grid_idxs = grid_idxs + torch.flip(centers_t[:, None, None], [-1])

    # Normalize to [-1, 1]
    grid_idxs = grid_idxs / torch.FloatTensor([(h - 1), (w - 1)]).cuda() * 2 - 1

    local_patches = F.grid_sample(rgbd[None].expand(len(centers_t), -1, -1, -1),
                                  grid_idxs,
                                  mode='nearest',
                                  align_corners=False)

    local_patches = local_patches.permute(0, 2, 3, 1).contiguous()

    return local_patches, grid_idxs


def new_extract_patches_debug(rgbd,
                              centers,
                              patch_size,
                              input_w,
                              input_h,
                              adaptive_patch=False,
                              anchor_w=0.1,
                              camera='realsense',
                              centers_depth=None):
    """New implementation with debug output."""
    device = rgbd.device if torch.is_tensor(rgbd) else 'cuda'

    if rgbd.dim() == 3:
        rgbd = rgbd.unsqueeze(0)
    _, C, H, W = rgbd.shape

    if not torch.is_tensor(centers):
        centers = torch.from_numpy(centers).float().to(device)
    else:
        centers = centers.to(device)

    x = torch.linspace(0, 1, patch_size, device=device, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(x, x, indexing='ij')
    grid_idxs = torch.stack([grid_x, grid_y], -1) - 0.5

    ratio = W / input_w
    centers_t = ratio * centers

    grid_idxs = grid_idxs[None].expand(len(centers_t), -1, -1, -1)

    if adaptive_patch:
        intrinsics = get_camera_intrinsic(camera)
        fx = intrinsics[0, 0]
        radius = torch.full((len(centers_t), ), anchor_w * 2, device=device)
        if centers_depth is not None:
            if not torch.is_tensor(centers_depth):
                centers_depth = torch.from_numpy(centers_depth).float().to(
                    device)
            else:
                centers_depth = centers_depth.to(device)
            radius = radius * fx / centers_depth
        grid_idxs = grid_idxs * radius[:, None, None, None]
    else:
        grid_idxs = grid_idxs * patch_size * ratio

    grid_idxs = grid_idxs + torch.flip(centers_t[:, None, None], [-1])

    grid_idxs = grid_idxs / torch.FloatTensor([H - 1, W - 1]).to(device) * 2 - 1

    local_patches = F.grid_sample(rgbd.expand(len(centers_t), -1, -1, -1),
                                  grid_idxs,
                                  mode='nearest',
                                  align_corners=False)

    local_patches = local_patches.permute(0, 2, 3, 1).contiguous()

    return local_patches, grid_idxs


if __name__ == '__main__':
    # Create dummy data
    C, H, W = 6, 360, 640
    patch_size = 64
    input_w, input_h = 640, 360
    n_centers = 2

    rgbd = torch.randn(C, H, W).cuda()
    centers = (np.random.rand(n_centers, 2) *
               np.array([[input_w, input_h]])).astype(np.float32)

    print('Input shapes:')
    print(f'  rgbd: {rgbd.shape}')
    print(f'  centers: {centers.shape}')
    print(f'  input_w, input_h: {input_w}, {input_h}')
    print(f'  patch_size: {patch_size}')

    # Original
    orig_patches, orig_grid = original_extract_patches(rgbd,
                                                       centers,
                                                       patch_size,
                                                       input_w,
                                                       input_h,
                                                       adaptive_patch=False,
                                                       anchor_w=0.1)

    # New
    new_patches, new_grid = new_extract_patches_debug(rgbd,
                                                      centers,
                                                      patch_size,
                                                      input_w,
                                                      input_h,
                                                      adaptive_patch=False,
                                                      anchor_w=0.1)

    print(f'\nOriginal grid_idxs shape: {orig_grid.shape}')
    print(f'New grid_idxs shape: {new_grid.shape}')

    print(
        f'\nGrid idxs diff (max): {torch.abs(orig_grid - new_grid).max().item()}'
    )
    print(
        f'Patches diff (max): {torch.abs(orig_patches - new_patches).max().item()}'
    )

    # Check intermediate values
    print('\n--- Debug Info ---')
    print(
        f'Original ratio calculation: w/input_w = {W}/{input_w} = {W/input_w}')

    # Test with simple known input
    print('\n--- Test with simple input ---')
    simple_rgbd = torch.zeros(3, 4, 4).cuda()
    simple_rgbd[0, :2, :2] = 1.0  # Mark top-left corner
    simple_centers = np.array([[2.0, 2.0]], dtype=np.float32)  # Center of image

    orig_simple, _ = original_extract_patches(simple_rgbd,
                                              simple_centers,
                                              2,
                                              4,
                                              4,
                                              adaptive_patch=False)
    new_simple, _ = new_extract_patches_debug(simple_rgbd,
                                              simple_centers,
                                              2,
                                              4,
                                              4,
                                              adaptive_patch=False)

    print(f'Simple test - original: {orig_simple[0, :, :, 0]}')
    print(f'Simple test - new: {new_simple[0, :, :, 0]}')
