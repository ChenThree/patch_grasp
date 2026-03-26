"""Test script to verify extract_local_patches function matches original
implementation."""

import sys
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
    """Original implementation from train.py for comparison."""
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

    # permute: [N, C, S, S] -> [N, S, S, C]
    local_patches = local_patches.permute(0, 2, 3, 1).contiguous()

    return local_patches


def test_basic_extraction():
    """Test basic patch extraction without adaptive patch."""
    print('Testing basic patch extraction (adaptive_patch=False)...')

    # Create dummy data
    C, H, W = 6, 360, 640  # RGB + XYZ
    patch_size = 64
    input_w, input_h = 640, 360
    n_centers = 10

    rgbd = torch.randn(C, H, W).cuda()
    centers = (np.random.rand(n_centers, 2) *
               np.array([[input_w, input_h]])).astype(np.float32)

    # Original implementation
    orig_patches = original_extract_patches(rgbd,
                                            centers,
                                            patch_size,
                                            input_w,
                                            input_h,
                                            adaptive_patch=False,
                                            anchor_w=0.1)

    # New function
    new_patches = extract_local_patches(rgbd,
                                        centers,
                                        patch_size,
                                        input_w,
                                        input_h,
                                        adaptive_patch=False,
                                        anchor_w=0.1,
                                        return_type='torch')

    # Compare
    diff = torch.abs(orig_patches - new_patches).max().item()
    print(f'  Max difference: {diff:.8f}')

    if diff < 1e-5:
        print('  ✓ PASS: Outputs match within tolerance')
        return True
    else:
        print('  ✗ FAIL: Outputs differ significantly')
        print(f'    Original shape: {orig_patches.shape}')
        print(f'    New shape: {new_patches.shape}')
        return False


def test_adaptive_patch():
    """Test adaptive patch extraction."""
    print('\nTesting adaptive patch extraction (adaptive_patch=True)...')

    C, H, W = 6, 360, 640
    patch_size = 64
    input_w, input_h = 640, 360
    n_centers = 10

    rgbd = torch.randn(C, H, W).cuda()
    centers = (np.random.rand(n_centers, 2) *
               np.array([[input_w, input_h]])).astype(np.float32)
    centers_depth = np.random.uniform(0.3, 1.0, n_centers).astype(np.float32)

    # Original implementation
    orig_patches = original_extract_patches(
        rgbd,
        centers,
        patch_size,
        input_w,
        input_h,
        adaptive_patch=True,
        anchor_w=0.1,
        camera='realsense',
        centers_depth=torch.from_numpy(centers_depth).cuda())

    # New function
    new_patches = extract_local_patches(rgbd,
                                        centers,
                                        patch_size,
                                        input_w,
                                        input_h,
                                        adaptive_patch=True,
                                        anchor_w=0.1,
                                        camera='realsense',
                                        centers_depth=centers_depth,
                                        return_type='torch')

    # Compare
    diff = torch.abs(orig_patches - new_patches).max().item()
    print(f'  Max difference: {diff:.8f}')

    if diff < 1e-5:
        print('  ✓ PASS: Outputs match within tolerance')
        return True
    else:
        print('  ✗ FAIL: Outputs differ significantly')
        return False


def test_numpy_output():
    """Test numpy output format."""
    print('\nTesting numpy output format...')

    C, H, W = 6, 360, 640
    patch_size = 64
    input_w, input_h = 640, 360
    n_centers = 5

    rgbd = torch.randn(C, H, W).cuda()
    centers = (np.random.rand(n_centers, 2) *
               np.array([[input_w, input_h]])).astype(np.float32)

    new_patches = extract_local_patches(rgbd,
                                        centers,
                                        patch_size,
                                        input_w,
                                        input_h,
                                        adaptive_patch=False,
                                        anchor_w=0.1,
                                        return_type='numpy')

    if isinstance(new_patches, np.ndarray):
        print(f'  ✓ PASS: Output is numpy array with shape {new_patches.shape}')
        return True
    else:
        print(f'  ✗ FAIL: Output type is {type(new_patches)}')
        return False


def test_shape_output():
    """Test output shapes are correct."""
    print('\nTesting output shapes...')

    C, H, W = 6, 360, 640
    patch_size = 64
    input_w, input_h = 640, 360
    n_centers = 10

    rgbd = torch.randn(C, H, W).cuda()
    centers = (np.random.rand(n_centers, 2) *
               np.array([[input_w, input_h]])).astype(np.float32)

    patches = extract_local_patches(rgbd,
                                    centers,
                                    patch_size,
                                    input_w,
                                    input_h,
                                    adaptive_patch=False,
                                    anchor_w=0.1,
                                    return_type='torch')

    expected_shape = (n_centers, patch_size, patch_size, C)
    if patches.shape == expected_shape:
        print(
            f'  ✓ PASS: Output shape {patches.shape} matches expected {expected_shape}'
        )
        return True
    else:
        print(
            f'  ✗ FAIL: Output shape {patches.shape} != expected {expected_shape}'
        )
        return False


if __name__ == '__main__':
    print('=' * 60)
    print('Testing extract_local_patches function')
    print('=' * 60)

    all_passed = True
    all_passed &= test_basic_extraction()
    all_passed &= test_adaptive_patch()
    all_passed &= test_numpy_output()
    all_passed &= test_shape_output()

    print('\n' + '=' * 60)
    if all_passed:
        print('All tests PASSED ✓')
        sys.exit(0)
    else:
        print('Some tests FAILED ✗')
        sys.exit(1)
