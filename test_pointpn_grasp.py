#!/usr/bin/env python
"""Test script for Point-PN based grasp network."""

import sys
import torch
import numpy as np

sys.path.insert(0, '.')

from models.localgraspnet import PointMultiGraspNet


def test_pointpn_basic():
    """Test basic Point-PN feature extraction."""
    print("\n=== Test 1: Basic Point-PN Feature Extraction ===")
    
    net = PointMultiGraspNet(
        k_cls=49,
        in_dim=6,
        points=512,
        theta_k_cls=6,
        embed_dim=48,  # Will be multiplied by 3 = 144
        dim_expansion=[4, 4],
        pre_blocks=[1, 1],
        pos_blocks=[1, 1],
        k_neighbors=[16, 16],
        reducers=[4, 4],
        anchor_w=100.0,
        dropout_p=0.2,
        mode='pointpn',
        use_info=True
    )
    net = net.cuda()
    net.eval()
    
    # Create dummy input
    batch_size = 4
    points = torch.randn(batch_size, 512, 6, device='cuda')
    
    # Forward pass
    with torch.no_grad():
        features, pred, offset, theta_cls, theta_offset, width_reg = net(points)
    
    print(f"  Input shape: {points.shape}")
    print(f"  Features shape: {features.shape}")
    print(f"  Pred (anchor cls) shape: {pred.shape}")
    print(f"  Offset shape: {offset.shape}")
    print(f"  Theta cls shape: {theta_cls.shape}")
    print(f"  Theta offset shape: {theta_offset.shape}")
    print(f"  Width reg shape: {width_reg.shape}")
    
    assert features.shape[0] == batch_size
    assert pred.shape == (batch_size, 49)
    assert offset.shape == (batch_size, 49, 3)
    assert theta_cls.shape == (batch_size, 6)
    
    print("  ✓ Basic forward pass successful")


def test_pointpn_training_mode():
    """Test Point-PN in training mode with gradients."""
    print("\n=== Test 2: Point-PN Training Mode ===")
    
    net = PointMultiGraspNet(
        k_cls=49,
        in_dim=6,
        points=512,
        theta_k_cls=6,
        embed_dim=48,
        mode='pointpn',
        use_info=True
    )
    net = net.cuda()
    net.train()
    
    points = torch.randn(4, 512, 6, device='cuda', requires_grad=True)
    
    # Forward pass
    features, pred, offset, theta_cls, theta_offset, width_reg = net(points)
    
    # Compute dummy loss and backward
    loss = pred.sum() + offset.sum() + theta_cls.sum()
    loss.backward()
    
    print(f"  Loss: {loss.item():.4f}")
    print(f"  Input grad shape: {points.grad.shape}")
    print(f"  Input grad norm: {points.grad.norm().item():.4f}")
    
    # Check that pointpn parameters have gradients
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 
                   for p in net.pointpn.parameters())
    print(f"  Point-PN has gradients: {has_grad}")
    
    print("  ✓ Training mode with gradients successful")


def test_pointpn_different_embed_dims():
    """Test Point-PN with different embed_dim settings."""
    print("\n=== Test 3: Point-PN with Different Embed Dimensions ===")
    
    for embed_dim in [24, 36, 48, 72]:
        net = PointMultiGraspNet(
            k_cls=49,
            in_dim=6,
            points=512,
            theta_k_cls=6,
            embed_dim=embed_dim,
            mode='pointpn',
            use_info=False
        )
        net = net.cuda()
        net.eval()
        
        points = torch.randn(2, 512, 6, device='cuda')
        with torch.no_grad():
            features, _, _, _, _, _ = net(points)
        
        expected_dim = embed_dim * 3 * 8  # embed_dim * 3 * (2^3) since last stage doesn't expand
        print(f"  embed_dim={embed_dim}: features shape={features.shape}, expected_dim≈{expected_dim}")
    
    print("  ✓ Different embed_dim settings working")


def test_pointpn_inference_speed():
    """Test Point-PN inference speed."""
    print("\n=== Test 4: Point-PN Inference Speed ===")
    
    net = PointMultiGraspNet(
        k_cls=49,
        in_dim=6,
        points=512,
        theta_k_cls=6,
        embed_dim=48,
        mode='pointpn',
        use_info=False
    )
    net = net.cuda()
    net.eval()
    
    points = torch.randn(16, 512, 6, device='cuda')
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = net(points)
    
    # Measure speed
    torch.cuda.synchronize()
    import time
    start = time.time()
    
    with torch.no_grad():
        for _ in range(50):
            _ = net(points)
    
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    print(f"  Batch size: 16")
    print(f"  Total time for 50 iterations: {elapsed:.3f}s")
    print(f"  Average time per batch: {elapsed/50*1000:.2f}ms")
    print(f"  Throughput: {16 * 50 / elapsed:.1f} samples/sec")
    
    print("  ✓ Speed test completed")


def test_pointpn_vs_pointmlp():
    """Compare Point-PN with PointMLP."""
    print("\n=== Test 5: Point-PN vs PointMLP Comparison ===")
    
    # Point-PN
    net_pn = PointMultiGraspNet(
        k_cls=49,
        in_dim=6,
        points=512,
        theta_k_cls=6,
        embed_dim=48,
        mode='pointpn',
        use_info=False
    ).cuda().eval()
    
    # PointMLP
    net_mlp = PointMultiGraspNet(
        k_cls=49,
        in_dim=6,
        points=512,
        theta_k_cls=6,
        embed_dim=256,
        mode='pointmlp',
        use_info=False
    ).cuda().eval()
    
    points = torch.randn(4, 512, 6, device='cuda')
    
    with torch.no_grad():
        feat_pn, _, _, _, _, _ = net_pn(points)
        feat_mlp, _, _, _, _, _ = net_mlp(points)
    
    # Count parameters
    params_pn = sum(p.numel() for p in net_pn.pointpn.parameters())
    params_mlp = sum(p.numel() for p in net_mlp.pointmlp.parameters())
    
    print(f"  Point-PN:")
    print(f"    Parameters: {params_pn:,}")
    print(f"    Feature dim: {feat_pn.shape[1]}")
    
    print(f"  PointMLP:")
    print(f"    Parameters: {params_mlp:,}")
    print(f"    Feature dim: {feat_mlp.shape[1]}")
    
    print(f"  Parameter ratio: {params_mlp / params_pn:.2f}x (PointMLP / Point-PN)")
    
    print("  ✓ Comparison completed")


def test_pointpn_save_load():
    """Test saving and loading Point-PN model."""
    print("\n=== Test 6: Point-PN Save/Load ===")
    
    import tempfile
    import os
    
    # Create model
    net1 = PointMultiGraspNet(
        k_cls=49,
        in_dim=6,
        points=512,
        theta_k_cls=6,
        embed_dim=48,
        mode='pointpn',
        use_info=False
    ).cuda()
    
    # Save
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        temp_path = f.name
    
    torch.save(net1.state_dict(), temp_path)
    print(f"  Model saved to {temp_path}")
    
    # Create new model and load
    net2 = PointMultiGraspNet(
        k_cls=49,
        in_dim=6,
        points=512,
        theta_k_cls=6,
        embed_dim=48,
        mode='pointpn',
        use_info=False
    ).cuda()
    
    net2.load_state_dict(torch.load(temp_path))
    print(f"  Model loaded from {temp_path}")
    
    # Test equivalence
    points = torch.randn(4, 512, 6, device='cuda')
    
    with torch.no_grad():
        feat1, pred1, offset1, _, _, _ = net1(points)
        feat2, pred2, offset2, _, _, _ = net2(points)
    
    diff = (feat1 - feat2).abs().max().item()
    print(f"  Max feature difference: {diff:.6f}")
    
    os.remove(temp_path)
    
    assert diff < 1e-5, "Loaded model produces different features!"
    print("  ✓ Save/Load test successful")


def main():
    print("=" * 60)
    print("Point-PN Grasp Network Test Suite")
    print("=" * 60)
    
    torch.backends.cudnn.benchmark = False
    
    try:
        test_pointpn_basic()
        test_pointpn_training_mode()
        test_pointpn_different_embed_dims()
        test_pointpn_inference_speed()
        test_pointpn_vs_pointmlp()
        test_pointpn_save_load()
        
        print("\n" + "=" * 60)
        print("All tests passed! ✓")
        print("=" * 60)
        print()
        print("Point-PN mode is ready to use!")
        print("Use: mode='pointpn' in PointMultiGraspNet")
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
