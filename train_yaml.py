#!/usr/bin/env python
"""Unified training script with YAML configuration support.

Usage:
    # Train with config file
    python train_yaml.py --config configs/detr_pointmlp.yaml

    # Override specific parameters
    python train_yaml.py --config configs/detr.yaml --training.epochs 100

    # Multi-GPU training with torchrun
    torchrun --nproc_per_node=2 train_yaml.py --config configs/detr.yaml

    # Resume from checkpoint
    python train_yaml.py --config configs/detr.yaml --training.resume checkpoints/best_model.pth
"""

import argparse
import logging
import os
from datetime import datetime

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from models.detr_head import DETRGraspLoss
from models.losses import compute_multicls_loss, compute_theta_width_loss
from models.unified_graspnet import UnifiedPatchMultiGraspNet
from trainers import AnchorTrainer, DETRTrainer, UnifiedTrainer
from utils.config import Config


def setup_distributed(config: Config):
    """Setup distributed training.
    
    Args:
        config: Configuration object
        
    Returns:
        world_size, rank, device
    """
    # Check if launched with torchrun (env vars set)
    if 'WORLD_SIZE' in os.environ and 'RANK' in os.environ:
        world_size = int(os.environ['WORLD_SIZE'])
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
    else:
        # Use config values
        world_size = config.get('training.distributed.world_size', 1)
        rank = config.get('training.distributed.rank', 0)
        local_rank = 0

    # Initialize process group if needed
    if world_size > 1:
        if not dist.is_initialized():
            backend = config.get('training.distributed.backend', 'gloo')
            init_method = config.get('training.distributed.init_method', 'env://')
            dist.init_process_group(
                backend=backend,
                init_method=init_method,
                world_size=world_size,
                rank=rank
            )
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    return world_size, rank, device


def create_optimizer(parameters, config: Config):
    """Create optimizer from config.
    
    Args:
        parameters: Model parameters to optimize
        config: Configuration object
        
    Returns:
        Optimizer instance
    """
    opt_type = config.get('optimizer.type', 'adamw').lower()
    lr = config.get('optimizer.lr', 0.001)
    weight_decay = config.get('optimizer.weight_decay', 1e-4)
    
    if opt_type == 'adam':
        optimizer = torch.optim.Adam(
            parameters,
            lr=lr,
            weight_decay=weight_decay,
            betas=config.get('optimizer.betas', [0.9, 0.999]),
            eps=config.get('optimizer.eps', 1e-8)
        )
    elif opt_type == 'adamw':
        optimizer = torch.optim.AdamW(
            parameters,
            lr=lr,
            weight_decay=weight_decay,
            betas=config.get('optimizer.betas', [0.9, 0.999]),
            eps=config.get('optimizer.eps', 1e-8)
        )
    elif opt_type == 'sgd':
        optimizer = torch.optim.SGD(
            parameters,
            lr=lr,
            weight_decay=weight_decay,
            momentum=config.get('optimizer.momentum', 0.9)
        )
    else:
        raise ValueError(f'Unknown optimizer type: {opt_type}')
    
    return optimizer


def create_scheduler(optimizer, config: Config):
    """Create learning rate scheduler from config.
    
    Args:
        optimizer: Optimizer instance
        config: Configuration object
        
    Returns:
        Scheduler instance or None
    """
    sched_type = config.get('optimizer.scheduler.type')
    if not sched_type:
        return None
    
    sched_type = sched_type.lower()
    epochs = config.get('training.epochs', 50)
    
    if sched_type == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.get('optimizer.scheduler.step_size', epochs // 2),
            gamma=config.get('optimizer.scheduler.gamma', 0.1)
        )
    elif sched_type == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.get('optimizer.scheduler.T_max', epochs),
            eta_min=config.get('optimizer.scheduler.eta_min', 0)
        )
    elif sched_type == 'multistep':
        milestones = config.get('optimizer.scheduler.milestones', [epochs // 2, epochs * 3 // 4])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=config.get('optimizer.scheduler.gamma', 0.1)
        )
    else:
        raise ValueError(f'Unknown scheduler type: {sched_type}')
    
    return scheduler


def create_detr_model(config: Config, device):
    """Create DETR model from config.
    
    Args:
        config: Configuration object
        device: Device to use
        
    Returns:
        Model instance
    """
    model = UnifiedPatchMultiGraspNet(
        k_cls=config.get('model.anchor_num', 6) ** 2,
        theta_k_cls=config.get('model.theta_k_cls', 6),
        feat_dim=config.get('model.feat_dim', 256),
        anchor_w=config.get('anchor.width', 60.0),
        geometry_encoder=config.get('model.geometry_encoder', 'pointmlp'),
        fusion_type=config.get('model.fusion_type', 'hyper_gmlp'),
        num_points=config.get('data.group_num', 512),
        embed_dim=config.get('model.embed_dim', 64),
        dropout_p=config.get('model.dropout_p', 0.2),
        use_info=config.get('model.use_info', True),
        use_detr_head=True,
        detr_num_queries=config.get('model.detr.num_queries', 32),
        detr_group_size=config.get('model.detr.group_size', 4)
    )
    return model.to(device)


def create_detr_criterion(config: Config, device):
    """Create DETR loss criterion from config.
    
    Args:
        config: Configuration object
        device: Device to use
        
    Returns:
        Criterion instance
    """
    # Calculate num_candidates from queries and group_size
    num_queries = config.get('model.detr.num_queries', 32)
    group_size = config.get('model.detr.group_size', 4)
    num_candidates = num_queries * group_size
    
    criterion = DETRGraspLoss(
        num_candidates=num_candidates,
        angle_weight=config.get('loss.angle_weight', 1.0),
        width_weight=config.get('loss.width_weight', 1.0),
        offset_weight=config.get('loss.offset_weight', 1.0),
        conf_weight=config.get('loss.conf_weight', 1.0)
    )
    return criterion.to(device)


def main():
    """Main training function."""
    # Parse arguments and load config
    parser = argparse.ArgumentParser(description='PatchGrasp Training with YAML Config')
    parser.add_argument('--config', '-c', type=str, required=True,
                        help='Path to YAML configuration file')
    parser.add_argument('--opts', nargs='*', default=[],
                        help='Override config options (e.g., training.epochs=100)')
    args = parser.parse_args()
    
    # Load config
    config = Config.from_yaml(args.config)
    if args.opts:
        config.update_from_args(args.opts)
    
    # Setup distributed training
    world_size, rank, device = setup_distributed(config)
    is_main = (rank == 0)
    
    # Setup logging
    log_format = f'[Rank {rank}] %(asctime)s - %(levelname)s - %(message)s' if world_size > 1 else '%(asctime)s - %(levelname)s - %(message)s'
    logging.basicConfig(level=logging.INFO, format=log_format)
    
    if is_main:
        logging.info('=' * 50)
        logging.info('PatchGrasp Training')
        logging.info('=' * 50)
        logging.info(f'Config file: {args.config}')
        logging.info(f'World size: {world_size}, Rank: {rank}')
    
    # Create directories (only on main process)
    save_dir = config.get('training.save_dir', './checkpoints')
    log_dir = config.get('training.log_dir', './logs')
    if is_main:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_dir = os.path.join(save_dir, timestamp)
        log_dir = os.path.join(log_dir, timestamp)
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        # Save config for reproducibility
        import yaml
        config_save_path = os.path.join(save_dir, 'config.yaml')
        with open(config_save_path, 'w') as f:
            yaml.dump(config.to_dict(), f)
        logging.info(f'Config saved to: {config_save_path}')
    
    # Create TensorBoard writer (only on main process)
    tb_writer = SummaryWriter(log_dir) if is_main else None
    
    # Get model type
    model_type = config.get('model.type', 'detr')
    
    # Create model
    if model_type == 'detr':
        model = create_detr_model(config, device)
    else:
        raise NotImplementedError(f'Model type {model_type} not yet supported in YAML mode')
    
    if is_main:
        logging.info(f'Model type: {model_type}')
        logging.info(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    # Wrap model with DDP if needed
    if world_size > 1:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device],
            output_device=device
        )
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model.parameters(), config)
    scheduler = create_scheduler(optimizer, config)
    
    # Create criterion/trainer based on model type
    if model_type == 'detr':
        criterion = create_detr_criterion(config, device)
        trainer = DETRTrainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            scheduler=scheduler,
            device=device,
            tb_writer=tb_writer,
            grad_clip_max_norm=config.get('training.grad_clip_max_norm', 5.0),
            log_interval=config.get('training.log_interval', 50),
            world_size=world_size,
            rank=rank
        )
    else:
        raise NotImplementedError(f'Trainer for {model_type} not yet implemented')
    
    # Resume from checkpoint if specified
    resume_path = config.get('training.resume')
    start_epoch = 0
    if resume_path and os.path.exists(resume_path):
        start_epoch = trainer.load_checkpoint(resume_path)
        if is_main:
            logging.info(f'Resumed from epoch {start_epoch}')
    
    # Create datasets (placeholder - implement actual dataset loading)
    # TODO: Implement actual dataset creation based on config
    logging.info('Dataset loading not yet implemented in YAML mode')
    logging.info('Please implement dataset creation based on your specific dataset')
    
    # Example:
    # train_dataset = create_dataset(config, mode='train')
    # val_dataset = create_dataset(config, mode='val')
    # 
    # train_sampler = DistributedSampler(train_dataset) if world_size > 1 else None
    # train_loader = DataLoader(
    #     train_dataset,
    #     batch_size=config.get('training.batch_size', 8),
    #     sampler=train_sampler,
    #     num_workers=config.get('training.num_workers', 4),
    #     pin_memory=True
    # )
    # 
    # val_loader = DataLoader(
    #     val_dataset,
    #     batch_size=config.get('validation.batch_size', 1),
    #     num_workers=config.get('training.num_workers', 4),
    #     pin_memory=True
    # )
    
    # Start training
    # trainer.train(
    #     train_loader=train_loader,
    #     val_loader=val_loader if config.get('validation.enabled', True) else None,
    #     epochs=config.get('training.epochs', 50),
    #     save_dir=save_dir,
    #     save_freq=config.get('training.save_freq', 5)
    # )
    
    if is_main:
        logging.info('Training setup complete (dataset loading needs implementation)')
    
    # Cleanup
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
