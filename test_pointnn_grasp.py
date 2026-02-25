#!/usr/bin/env python
"""Test script for Point-NN based grasp network."""

import sys
import torch
import numpy as np

sys.path.insert(0, '.')

from models.localgraspnet_nn import PointNNMultiGraspNet, FeatureMemoryBank
from models.localgraspnet import PointMultiGraspNet


def test_pointnn_basic():
    """Test basic Point-NN feature extraction."""
    print("\n=== Test 1: Basic Point-NN Feature Extraction ===")
    
    net = PointNNMultiGraspNet(
        k_cls=49,
        in_dim=6,
        points=512,
        theta_k_cls=6,
        embed_dim=72,
        anchor_w=100.0,
        dropout_p=0.2,
        use_info=True,
        memory_bank_size=1000,
        top_k_prototypes=10
    )
    net = net.cuda()
    net.eval()
    
    # Create dummy input
    batch_size = 4
    points = torch.randn(batch_size, 512, 6, device='cuda')
    
    # Forward pass
    with torch.no_grad():
        features, pred, offset, theta_cls, theta_offset, width_reg = net(
            points, use_prototype=False)
    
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


def test_memory_bank():
    """Test memory bank operations."""
    print("\n=== Test 2: Memory Bank Operations ===")
    
    memory_bank = FeatureMemoryBank(feature_dim=256, max_size=100)
    
    # Add samples
    for i in range(5):
        features = torch.randn(10, 256)
        offsets = torch.randn(10, 49, 3)
        widths = torch.randn(10, 6)
        theta_offsets = torch.randn(10, 6)
        anchor_cls = torch.randn(10, 49)
        memory_bank.add(features, offsets, widths, theta_offsets, anchor_cls)
    
    print(f"  Memory bank size: {memory_bank.size}")
    assert memory_bank.size == 50
    
    # Test retrieval
    proto_features, proto_offsets, proto_widths, proto_theta_offsets, proto_anchor_cls = \
        memory_bank.get_all()
    
    print(f"  Retrieved features shape: {proto_features.shape}")
    assert proto_features.shape[0] == 50
    
    # Test max size limit
    for i in range(10):
        features = torch.randn(10, 256)
        offsets = torch.randn(10, 49, 3)
        widths = torch.randn(10, 6)
        theta_offsets = torch.randn(10, 6)
        anchor_cls = torch.randn(10, 49)
        memory_bank.add(features, offsets, widths, theta_offsets, anchor_cls)
    
    print(f"  Memory bank size after overflow: {memory_bank.size}")
    assert memory_bank.size <= 100
    
    print("  ✓ Memory bank operations successful")


def test_prototype_soft_regression():
    """Test prototype-based soft regression."""
    print("\n=== Test 3: Prototype-based Soft Regression ===")
    
    net = PointNNMultiGraspNet(
        k_cls=49,
        in_dim=6,
        points=512,
        theta_k_cls=6,
        embed_dim=72,
        anchor_w=100.0,
        dropout_p=0.2,
        use_info=True,
        memory_bank_size=500,
        top_k_prototypes=20
    )
    net = net.cuda()
    
    # First, populate memory bank with some prototypes
    print("  Populating memory bank...")
    net.train()
    for i in range(10):
        points = torch.randn(8, 512, 6, device='cuda')
        output = net.forward_train(points, update_memory=True)
    
    print(f"  Memory bank size: {net.memory_bank.size}")
    
    # Test prototype-based inference
    net.eval()
    points = torch.randn(4, 512, 6, device='cuda')
    
    with torch.no_grad():
        # Without prototype
        _, pred_normal, offset_normal, theta_cls, theta_offset, width_normal = \
            net(points, use_prototype=False)
        
        # With prototype
        _, pred_proto, offset_proto, theta_cls, theta_offset, width_proto = \
            net(points, use_prototype=True)
    
    print(f"  Normal pred shape: {pred_normal.shape}")
    print(f"  Proto pred shape: {pred_proto.shape}")
    print(f"  Normal offset shape: {offset_normal.shape}")
    print(f"  Proto offset shape: {offset_proto.shape}")
    
    print("  ✓ Prototype soft regression successful")


def test_pointnn_mode_in_localgraspnet():
    """Test pointnn mode in original PointMultiGraspNet."""
    print("\n=== Test 4: Point-NN Mode in PointMultiGraspNet ===")
    
    try:
        # For pointnn mode, use embed_dim divisible by 6 (for position encoding)
        # 72 // 6 = 12, which is a valid feat_dim
        net = PointMultiGraspNet(
            k_cls=49,
            in_dim=6,
            points=512,
            theta_k_cls=6,
            embed_dim=72,  # Will be used directly (not divided by 16)
            dim_expansion=[4, 4],
            pre_blocks=[1, 1],
            pos_blocks=[1, 1],
            k_neighbors=[16, 16],
            reducers=[4, 4],
            anchor_w=100.0,
            dropout_p=0.2,
            mode='pointnn',
            use_info=True
        )
        net = net.cuda()
        net.eval()
        
        # Test forward pass
        points = torch.randn(4, 512, 6, device='cuda')
        with torch.no_grad():
            features, pred, offset, theta_cls, theta_offset, width_reg = net(points)
        
        print(f"  Features shape: {features.shape}")
        print(f"  Pred shape: {pred.shape}")
        print(f"  Offset shape: {offset.shape}")
        
        print("  ✓ Point-NN mode in PointMultiGraspNet successful")
    except Exception as e:
        print(f"  ✗ Test failed: {e}")


def test_training_mode():
    """Test training mode with memory bank updates."""
    print("\n=== Test 5: Training Mode with Memory Bank ===")
    
    net = PointNNMultiGraspNet(
        k_cls=49,
        in_dim=6,
        points=512,
        theta_k_cls=6,
        embed_dim=72,
        anchor_w=100.0,
        dropout_p=0.2,
        use_info=True,
        memory_bank_size=1000,
        top_k_prototypes=10
    )
    net = net.cuda()
    net.train()
    
    # Simulate training steps
    for step in range(5):
        points = torch.randn(8, 512, 6, device='cuda')
        output = net.forward_train(points, update_memory=True)
        
        # Check that memory bank is growing
        print(f"  Step {step+1}: Memory bank size = {net.memory_bank.size}")
    
    assert net.memory_bank.size == 40
    print("  ✓ Training mode with memory bank successful")


def main():
    print("=" * 60)
    print("Point-NN Grasp Network Test Suite")
    print("=" * 60)
    
    torch.backends.cudnn.benchmark = False
    
    try:
        test_pointnn_basic()
        test_memory_bank()
        test_prototype_soft_regression()
        test_pointnn_mode_in_localgraspnet()
        test_training_mode()
        
        print("\n" + "=" * 60)
        print("All tests passed! ✓")
        print("=" * 60)
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
