"""
Training Script for End-to-End Homography Estimation

Usage:
    python train.py --data_dir /path/to/images --epochs 100
    python train.py --train_dir /path/to/train --val_dir /path/to/val --epochs 100
    python train.py --synthetic --epochs 50  # Use synthetic data

Features:
- Curriculum learning for gradual difficulty increase
- XFeat supervision for better convergence (optional)
- Robust loss functions
- Mixed precision training support

Training logs are saved with timestamp:
    checkpoints/YYYYMMDD_HHMMSS/
    ├── best.pth          # Best model (lowest MACE)
    ├── last.pth          # Last epoch model
    ├── epoch_XXX.pth     # Periodic checkpoints
    ├── logs/             # TensorBoard logs
    ├── train.log         # Training log file
    └── metrics.csv       # Per-epoch metrics
"""

import os
import sys
import json
import csv
import logging
import argparse
import time
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from model import HomographyNet, IterativeHomographyNet, HomographyLoss
from model.losses import mace_loss, XFeatSupervisor
from dataset import create_dataloader, HomographyDataset


def setup_logging(save_dir, log_file='train.log'):
    """
    Setup logging to both console and file
    
    Args:
        save_dir: Directory to save log file
        log_file: Log file name
    Returns:
        logger: Configured logger
    """
    log_path = os.path.join(save_dir, log_file)
    
    # Create logger
    logger = logging.getLogger('HomographyTraining')
    logger.setLevel(logging.INFO)
    
    # Clear existing handlers
    logger.handlers = []
    
    # File handler
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.INFO)
    file_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', 
                                     datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    return logger


class MetricsLogger:
    """
    Logger for saving per-epoch metrics to CSV
    """
    def __init__(self, save_dir, filename='metrics.csv'):
        self.csv_path = os.path.join(save_dir, filename)
        self.metrics_list = []
        self.fieldnames = [
            'epoch', 'timestamp',
            'train_loss', 'train_mace', 'train_corner_loss', 'train_param_loss',
            'train_flow_loss', 'train_feat_loss', 'train_xfeat_loss',
            'val_loss', 'val_mace', 'val_corner_loss', 'val_param_loss', 'val_feat_loss',
            'lr', 'best_mace', 'is_best'
        ]
        
        # Create CSV with headers
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()
    
    def log(self, metrics_dict):
        """Add metrics for one epoch"""
        # Add timestamp
        metrics_dict['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Fill missing fields with None
        for field in self.fieldnames:
            if field not in metrics_dict:
                metrics_dict[field] = None
        
        self.metrics_list.append(metrics_dict)
        
        # Append to CSV
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(metrics_dict)
    
    def get_all_metrics(self):
        """Return all logged metrics"""
        return self.metrics_list


def parse_args():
    parser = argparse.ArgumentParser(description='Train Homography Estimation Network')
    
    # Data
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Directory containing training images (used if train_dir/val_dir not specified)')
    parser.add_argument('--train_dir', type=str, default=None,
                        help='Directory containing training images (overrides data_dir for training)')
    parser.add_argument('--val_dir', type=str, default=None,
                        help='Directory containing validation images (overrides data_dir for validation)')
    parser.add_argument('--synthetic', action='store_true',
                        help='Use synthetic data for training')
    parser.add_argument('--img_size', type=int, nargs=2, default=[256, 256],
                        help='Image size (H, W)')
    parser.add_argument('--difficulty', type=float, default=0.3,
                        help='Homography difficulty (0-1)')
    parser.add_argument('--homography_type', type=str, default='4point',
                        choices=['random', '4point', 'mixed'],
                        help='Homography generation type')
    
    # Model
    parser.add_argument('--head_type', type=str, default='attention',
                        choices=['simple', 'attention'],
                        help='Homography head type')
    parser.add_argument('--iterative', action='store_true',
                        help='Use iterative refinement')
    parser.add_argument('--num_iterations', type=int, default=2,
                        help='Number of refinement iterations')
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Hidden dimension in head')
    parser.add_argument('--xfeat_pretrained', type=str, default=None,
                        help='Path to XFeat pretrained weights (xfeat.pt) for faster convergence')
    
    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--lr_backbone', type=float, default=1e-5,
                        help='Learning rate for backbone')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--use_curriculum', action='store_true',
                        help='Enable curriculum learning (gradually increase difficulty)')
    parser.add_argument('--use_amp', action='store_true',
                        help='Use automatic mixed precision training')
    
    # Loss weights
    parser.add_argument('--corner_weight', type=float, default=1.0,
                        help='Weight for corner loss')
    parser.add_argument('--param_weight', type=float, default=0.1,
                        help='Weight for parameter loss')
    parser.add_argument('--flow_weight', type=float, default=0.5,
                        help='Weight for grid flow loss')
    parser.add_argument('--feat_weight', type=float, default=0.1,
                        help='Weight for feature consistency loss')
    parser.add_argument('--use_robust_corner', action='store_true', default=True,
                        help='Use Huber-style robust corner loss')
    parser.add_argument('--robust_delta', type=float, default=5.0,
                        help='Delta threshold for robust corner loss (pixels)')
    
    # XFeat supervision
    parser.add_argument('--xfeat_weight', type=float, default=0.0,
                        help='Weight for XFeat MAGSAC supervision loss (0 to disable)')
    parser.add_argument('--xfeat_prob', type=float, default=0.1,
                        help='Probability to compute XFeat supervision (for efficiency)')
    parser.add_argument('--xfeat_weights_path', type=str, 
                        default='/home/wy/model_pipeline/match/weights/xfeat.pt',
                        help='Path to XFeat weights for supervision')
    
    # Checkpoint
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--save_freq', type=int, default=0,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='Experiment name (default: timestamp)')
    
    # Misc
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility"""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_model(args):
    """Create model based on arguments"""
    if args.iterative:
        model = IterativeHomographyNet(
            num_iterations=args.num_iterations,
            feat_dim=64,
            hidden_dim=args.hidden_dim,
            xfeat_pretrained=args.xfeat_pretrained
        )
    else:
        model = HomographyNet(
            head_type=args.head_type,
            feat_dim=64,
            hidden_dim=args.hidden_dim,
            xfeat_pretrained=args.xfeat_pretrained
        )
    
    return model


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, 
                writer=None, logger=None, scaler=None, use_amp=False,
                xfeat_supervisor=None, xfeat_weight=0.0, xfeat_prob=0.1):
    """Train for one epoch"""
    model.train()
    
    total_loss = 0
    total_mace = 0
    total_corner_loss = 0
    total_param_loss = 0
    total_flow_loss = 0
    total_feat_loss = 0
    total_xfeat_loss = 0
    num_batches = 0
    num_xfeat_valid = 0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    
    for batch_idx, batch in enumerate(pbar):
        # Use non_blocking=True for faster GPU transfer (with pin_memory)
        img1 = batch['img1'].to(device, non_blocking=True)
        img2 = batch['img2'].to(device, non_blocking=True)
        H_gt = batch['H'].to(device, non_blocking=True)
        delta_h_gt = batch['delta_h'].to(device, non_blocking=True)
        
        # Forward with optional AMP
        optimizer.zero_grad()
        
        if use_amp and scaler is not None:
            with autocast():
                H_pred, delta_h_pred, feat1, feat2 = model(img1, img2, return_features=True)
                losses = criterion(H_pred, delta_h_pred, H_gt, delta_h_gt, 
                                 feat1=feat1, feat2=feat2)
                loss = losses['total']
                
                # XFeat supervision (computed outside AMP for accuracy)
                if xfeat_supervisor is not None and xfeat_weight > 0:
                    with torch.no_grad():
                        xfeat_loss, n_valid = xfeat_supervisor.compute_supervision_loss(
                            img1, img2, H_pred.float(), 
                            tuple(img1.shape[-2:]), 
                            prob=xfeat_prob
                        )
                    if n_valid > 0:
                        loss = loss + xfeat_weight * xfeat_loss
                        total_xfeat_loss += xfeat_loss.item()
                        num_xfeat_valid += n_valid
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            H_pred, delta_h_pred, feat1, feat2 = model(img1, img2, return_features=True)
            losses = criterion(H_pred, delta_h_pred, H_gt, delta_h_gt,
                             feat1=feat1, feat2=feat2)
            loss = losses['total']
            
            # XFeat supervision
            if xfeat_supervisor is not None and xfeat_weight > 0:
                with torch.no_grad():
                    xfeat_loss, n_valid = xfeat_supervisor.compute_supervision_loss(
                        img1, img2, H_pred, 
                        tuple(img1.shape[-2:]), 
                        prob=xfeat_prob
                    )
                if n_valid > 0:
                    loss = loss + xfeat_weight * xfeat_loss
                    total_xfeat_loss += xfeat_loss.item()
                    num_xfeat_valid += n_valid
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        # Metrics (keep on GPU, only convert to float at end)
        with torch.no_grad():
            mace = mace_loss(H_pred, H_gt, img1.shape[-2:]).mean()
        
        # Accumulate
        total_loss += loss.item()
        total_mace += mace.item()
        total_corner_loss += losses.get('corner', torch.tensor(0.0, device=device)).item()
        total_param_loss += losses.get('param', torch.tensor(0.0, device=device)).item()
        total_flow_loss += losses.get('flow', torch.tensor(0.0, device=device)).item()
        total_feat_loss += losses.get('feat', torch.tensor(0.0, device=device)).item()
        num_batches += 1
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'mace': f'{mace.item():.2f}px'
        })
        
        # Log to tensorboard
        if writer is not None:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar('train/loss_step', loss.item(), global_step)
            writer.add_scalar('train/mace_step', mace.item(), global_step)
    
    avg_loss = total_loss / num_batches
    avg_mace = total_mace / num_batches
    avg_corner_loss = total_corner_loss / num_batches
    avg_param_loss = total_param_loss / num_batches
    avg_flow_loss = total_flow_loss / num_batches
    avg_feat_loss = total_feat_loss / num_batches
    avg_xfeat_loss = total_xfeat_loss / max(1, num_xfeat_valid)
    
    return {
        'loss': avg_loss,
        'mace': avg_mace,
        'corner_loss': avg_corner_loss,
        'param_loss': avg_param_loss,
        'flow_loss': avg_flow_loss,
        'feat_loss': avg_feat_loss,
        'xfeat_loss': avg_xfeat_loss,
        'xfeat_samples': num_xfeat_valid
    }


@torch.no_grad()
def validate(model, dataloader, criterion, device, use_amp=False):
    """Validate model - optimized for GPU computation"""
    model.eval()
    
    # Use GPU tensors for accumulation (faster)
    total_loss = torch.tensor(0.0, device=device)
    total_mace = torch.tensor(0.0, device=device)
    total_corner_loss = torch.tensor(0.0, device=device)
    total_param_loss = torch.tensor(0.0, device=device)
    total_feat_loss = torch.tensor(0.0, device=device)
    num_batches = 0
    
    for batch in tqdm(dataloader, desc='Validating'):
        img1 = batch['img1'].to(device, non_blocking=True)
        img2 = batch['img2'].to(device, non_blocking=True)
        H_gt = batch['H'].to(device, non_blocking=True)
        delta_h_gt = batch['delta_h'].to(device, non_blocking=True)
        
        if use_amp:
            with autocast():
                H_pred, delta_h_pred, feat1, feat2 = model(img1, img2, return_features=True)
                losses = criterion(H_pred.float(), delta_h_pred.float(), H_gt, delta_h_gt,
                                 feat1=feat1, feat2=feat2)
        else:
            H_pred, delta_h_pred, feat1, feat2 = model(img1, img2, return_features=True)
            losses = criterion(H_pred, delta_h_pred, H_gt, delta_h_gt,
                             feat1=feat1, feat2=feat2)
        
        mace = mace_loss(H_pred.float(), H_gt, img1.shape[-2:]).mean()
        
        # Accumulate on GPU
        total_loss += losses['total']
        total_mace += mace
        total_corner_loss += losses.get('corner', torch.tensor(0.0, device=device))
        total_param_loss += losses.get('param', torch.tensor(0.0, device=device))
        total_feat_loss += losses.get('feat', torch.tensor(0.0, device=device))
        num_batches += 1
    
    # Convert to CPU only once at the end
    return {
        'loss': (total_loss / num_batches).item(),
        'mace': (total_mace / num_batches).item(),
        'corner_loss': (total_corner_loss / num_batches).item(),
        'param_loss': (total_param_loss / num_batches).item(),
        'feat_loss': (total_feat_loss / num_batches).item()
    }


def save_checkpoint(model, optimizer, scheduler, epoch, metrics, save_path, args=None):
    """
    Save checkpoint with all training state
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'metrics': metrics,
        'args': vars(args) if args else None
    }
    torch.save(checkpoint, save_path)


def save_config(args, save_dir):
    """Save training configuration to JSON"""
    config_path = os.path.join(save_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=4)


def main():
    args = parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # Create save directory with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.exp_name:
        exp_name = f"{timestamp}_{args.exp_name}"
    else:
        exp_name = timestamp
    
    save_dir = os.path.join(args.save_dir, exp_name)
    os.makedirs(save_dir, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(save_dir)
    metrics_logger = MetricsLogger(save_dir)
    
    # Log start info
    logger.info("=" * 60)
    logger.info("Homography Estimation Training")
    logger.info("=" * 60)
    logger.info(f"Experiment: {exp_name}")
    logger.info(f"Save directory: {save_dir}")
    logger.info(f"Device: {device}")
    logger.info(f"Timestamp: {timestamp}")
    logger.info("")
    
    # Save config
    save_config(args, save_dir)
    logger.info("Training configuration:")
    for key, val in vars(args).items():
        logger.info(f"  {key}: {val}")
    logger.info("")
    
    # Tensorboard
    writer = SummaryWriter(log_dir=os.path.join(save_dir, 'logs'))
    
    # Data
    logger.info('Creating dataloaders (grayscale images)...')
    
    # Determine train and val directories
    train_img_dir = args.train_dir or args.data_dir
    val_img_dir = args.val_dir or args.data_dir
    
    if train_img_dir:
        logger.info(f"  Training images from: {train_img_dir}")
    if val_img_dir:
        logger.info(f"  Validation images from: {val_img_dir}")
    
    # Create dataloaders
    train_loader = create_dataloader(
        img_dir=train_img_dir,
        batch_size=args.batch_size,
        img_size=tuple(args.img_size),
        difficulty=args.difficulty,
        num_workers=args.num_workers,
        synthetic=args.synthetic or train_img_dir is None,
        homography_type=args.homography_type,
        use_curriculum=args.use_curriculum,
        epoch=0,
        max_epochs=args.epochs
    )
    
    val_loader = create_dataloader(
        img_dir=val_img_dir,
        batch_size=args.batch_size,
        img_size=tuple(args.img_size),
        difficulty=args.difficulty,
        num_workers=args.num_workers,
        synthetic=args.synthetic or val_img_dir is None,
        homography_type=args.homography_type,
        use_curriculum=False,  # Don't use curriculum for validation
        epoch=0,
        max_epochs=args.epochs
    )
    logger.info(f"  Train batches: {len(train_loader)}")
    logger.info(f"  Val batches: {len(val_loader)}")
    logger.info(f"  Homography type: {args.homography_type}")
    logger.info(f"  Curriculum learning: {args.use_curriculum}")
    logger.info("")
    
    # Model
    logger.info('Creating model...')
    model = create_model(args).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Backbone: XFeat-compatible")
    logger.info(f"  Head type: {args.head_type}")
    logger.info(f"  Total parameters: {total_params:,}")
    logger.info(f"  Trainable parameters: {trainable_params:,}")
    logger.info("")
    
    # Loss
    criterion = HomographyLoss(
        corner_weight=args.corner_weight,
        param_weight=args.param_weight,
        flow_weight=args.flow_weight,
        feat_weight=args.feat_weight,
        img_size=tuple(args.img_size),
        use_robust_corner=args.use_robust_corner,
        robust_delta=args.robust_delta
    )
    
    # XFeat supervisor (optional)
    xfeat_supervisor = None
    if args.xfeat_weight > 0 and os.path.exists(args.xfeat_weights_path):
        logger.info(f"  Enabling XFeat supervision (weight={args.xfeat_weight}, prob={args.xfeat_prob})")
        xfeat_supervisor = XFeatSupervisor(
            xfeat_weights=args.xfeat_weights_path,
            device=device,
            top_k=2000,
            min_matches=8
        )
    
    # Optimizer
    param_groups = model.get_param_groups(
        lr_backbone=args.lr_backbone,
        lr_head=args.lr
    )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    
    # AMP scaler
    scaler = GradScaler() if args.use_amp else None
    
    # Resume
    start_epoch = 0
    best_mace = float('inf')
    
    if args.resume:
        logger.info(f'Resuming from {args.resume}')
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if checkpoint.get('scheduler_state_dict'):
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        if 'metrics' in checkpoint and 'best_mace' in checkpoint['metrics']:
            best_mace = checkpoint['metrics']['best_mace']
        logger.info(f"  Resumed from epoch {start_epoch}")
        logger.info("")
    
    # Training loop
    logger.info("=" * 60)
    logger.info("Starting training...")
    logger.info("  Loss components:")
    logger.info(f"    - Corner (robust={args.use_robust_corner}): weight={args.corner_weight}")
    logger.info(f"    - Parameter: weight={args.param_weight}")
    logger.info(f"    - Grid Flow: weight={args.flow_weight}")
    logger.info(f"    - Feature Consistency: weight={args.feat_weight}")
    if args.xfeat_weight > 0:
        logger.info(f"    - XFeat supervision: weight={args.xfeat_weight}, prob={args.xfeat_prob}")
    logger.info("=" * 60)
    
    train_start_time = time.time()
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start_time = time.time()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Update curriculum epoch in dataset
        if args.use_curriculum and hasattr(train_loader.dataset, 'set_epoch'):
            train_loader.dataset.set_epoch(epoch)
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, 
            writer, logger, scaler, args.use_amp,
            xfeat_supervisor, args.xfeat_weight, args.xfeat_prob
        )
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device, args.use_amp)
        
        # Update scheduler
        scheduler.step()
        
        # Check if best
        is_best = val_metrics['mace'] < best_mace
        if is_best:
            best_mace = val_metrics['mace']
        
        epoch_time = time.time() - epoch_start_time
        
        # Log metrics
        log_msg = (
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train MACE: {train_metrics['mace']:.2f}px | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val MACE: {val_metrics['mace']:.2f}px | "
            f"Best MACE: {best_mace:.2f}px | "
            f"LR: {current_lr:.2e} | "
            f"Time: {epoch_time:.1f}s"
        )
        if is_best:
            log_msg += " *"
        logger.info(log_msg)
        
        # Save metrics to CSV
        metrics_logger.log({
            'epoch': epoch,
            'train_loss': train_metrics['loss'],
            'train_mace': train_metrics['mace'],
            'train_corner_loss': train_metrics['corner_loss'],
            'train_param_loss': train_metrics['param_loss'],
            'train_flow_loss': train_metrics.get('flow_loss', 0),
            'train_feat_loss': train_metrics.get('feat_loss', 0),
            'train_xfeat_loss': train_metrics.get('xfeat_loss', 0),
            'val_loss': val_metrics['loss'],
            'val_mace': val_metrics['mace'],
            'val_corner_loss': val_metrics['corner_loss'],
            'val_param_loss': val_metrics['param_loss'],
            'val_feat_loss': val_metrics.get('feat_loss', 0),
            'lr': current_lr,
            'best_mace': best_mace,
            'is_best': is_best
        })
        
        # Log to tensorboard
        writer.add_scalar('train/loss', train_metrics['loss'], epoch)
        writer.add_scalar('train/mace', train_metrics['mace'], epoch)
        writer.add_scalar('train/corner_loss', train_metrics['corner_loss'], epoch)
        writer.add_scalar('train/param_loss', train_metrics['param_loss'], epoch)
        writer.add_scalar('train/flow_loss', train_metrics.get('flow_loss', 0), epoch)
        writer.add_scalar('train/feat_loss', train_metrics.get('feat_loss', 0), epoch)
        writer.add_scalar('train/xfeat_loss', train_metrics.get('xfeat_loss', 0), epoch)
        writer.add_scalar('val/loss', val_metrics['loss'], epoch)
        writer.add_scalar('val/mace', val_metrics['mace'], epoch)
        writer.add_scalar('val/corner_loss', val_metrics['corner_loss'], epoch)
        writer.add_scalar('val/param_loss', val_metrics['param_loss'], epoch)
        writer.add_scalar('val/feat_loss', val_metrics.get('feat_loss', 0), epoch)
        writer.add_scalar('train/lr', current_lr, epoch)
        writer.add_scalar('val/best_mace', best_mace, epoch)
        
        # Checkpoint metrics
        checkpoint_metrics = {
            'train': train_metrics,
            'val': val_metrics,
            'best_mace': best_mace,
            'lr': current_lr
        }
        
        # Save best model
        if is_best:
            save_checkpoint(
                model, optimizer, scheduler, epoch, checkpoint_metrics,
                os.path.join(save_dir, 'best.pth'), args
            )
            logger.info(f"  -> Saved best model (MACE: {best_mace:.2f}px)")
        
        # Save last model (every epoch)
        save_checkpoint(
            model, optimizer, scheduler, epoch, checkpoint_metrics,
            os.path.join(save_dir, 'last.pth'), args
        )
        
        # Save periodic checkpoint (only if save_freq > 0)
        if args.save_freq > 0 and (epoch + 1) % args.save_freq == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, checkpoint_metrics,
                os.path.join(save_dir, f'epoch_{epoch:03d}.pth'), args
            )
            logger.info(f"  -> Saved checkpoint: epoch_{epoch:03d}.pth")
    
    # Training complete
    total_time = time.time() - train_start_time
    logger.info("")
    logger.info("=" * 60)
    logger.info("Training Complete!")
    logger.info("=" * 60)
    logger.info(f"Total training time: {total_time/3600:.2f} hours")
    logger.info(f"Best MACE: {best_mace:.2f}px")
    logger.info(f"Checkpoints saved to: {save_dir}")
    logger.info(f"  - best.pth: Best model")
    logger.info(f"  - last.pth: Last epoch model")
    logger.info(f"  - metrics.csv: Per-epoch metrics")
    logger.info(f"  - train.log: Training log")
    logger.info(f"  - config.json: Training configuration")
    logger.info("=" * 60)
    
    writer.close()


if __name__ == '__main__':
    main()
