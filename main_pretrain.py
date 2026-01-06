#!/usr/bin/env python3
"""
Medical Anomaly Detection - Masked Autoencoder Pretraining

This module implements the pretraining phase for masked autoencoders
specifically designed for medical image anomaly detection.

Author: Medical AI Research Team
License: MIT
"""

import argparse
import datetime
import json
import os
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import timm
import torch
import torch.backends.cudnn as cudnn
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.tensorboard import SummaryWriter
from PIL import Image

# Suppress specific warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)

# Version compatibility check
try:
    assert timm.__version__ == "0.3.2"
except AssertionError:
    print(f"Warning: timm version {timm.__version__} detected. Recommended version is 0.3.2")

import timm.optim.optim_factory as optim_factory
import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler
import models_mae
from engine_pretrain import train_one_epoch

"""        
 
python3 main_pretrain.py \
    --batch_size 64 \
    --model mae_vit_base_patch16 \
    --mask_ratio 0.75 \
    --epochs 1600 \
    --warmup_epochs 40 \
    --output_dir mae_mask_ratio_0.75 \
    --blr 1.5e-4 --weight_decay 0.05 \
    --batch_size=128 \
    --data_path /media/lili/SSD2/datasets/brats/BraTS2020_training_data/split/train
         
      
python3 main_pretrain.py \
    --img_size 64 \
    --patch_size 16 \
    --model mae_vit_base_patch16 \
    --mask_ratio 0.75 \
    --epochs 1600 \
    --warmup_epochs 40 \
    --output_dir mae_luna16_patch_16_mask_ratio_0.75_unnorm \
    --blr 1.5e-4 --weight_decay 0.05 \
    --batch_size=2048 \
    --data_path /media/lili/SSD2/datasets/luna16/luna16/train_unnorm
     
"""


def get_args_parser():
    """
    Configure command line arguments for MAE pretraining.
    
    Returns:
        argparse.ArgumentParser: Configured argument parser
    """
    parser = argparse.ArgumentParser('MAE Medical Image Pre-training', add_help=False)
    
    # Training parameters
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus)')
    parser.add_argument('--epochs', default=1600, type=int,
                        help='Number of training epochs')
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations for larger effective batch size')

    # Model architecture parameters
    parser.add_argument('--model', default='mae_vit_base_patch16', type=str, metavar='MODEL',
                        help='Name of model architecture to train')
    parser.add_argument('--img_size', default=224, type=int,
                        help='Input image size (square images assumed)')
    parser.add_argument('--patch_size', default=16, type=int,
                        help='Patch size for vision transformer')
    parser.add_argument('--mask_ratio', default=0.75, type=float,
                        help='Masking ratio (percentage of removed patches)')

    # Loss function parameters
    parser.add_argument('--norm_pix_loss', action='store_true',
                        help='Use normalized pixels as targets for loss computation')
    parser.set_defaults(norm_pix_loss=False)
    parser.add_argument('--apply_loss_on_unmasked', action='store_true',
                        help='Apply reconstruction loss on unmasked tokens')
    parser.set_defaults(apply_loss_on_unmasked=False)

    # Optimization parameters
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='Weight decay coefficient')
    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='Learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1.5e-4, metavar='LR',
                        help='Base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='Lower lr bound for cyclic schedulers')
    parser.add_argument('--warmup_epochs', type=int, default=40, metavar='N',
                        help='Epochs to warmup learning rate')

    # Dataset and I/O parameters
    parser.add_argument('--data_path', default='./data/train', type=str,
                        help='Path to training dataset')
    parser.add_argument('--output_dir', default='./checkpoints/mae_pretrained',
                        help='Directory to save model checkpoints')
    parser.add_argument('--log_dir', default='./logs/mae_pretrained',
                        help='Directory for tensorboard logs')
    
    # System parameters
    parser.add_argument('--device', default='cuda',
                        help='Device to use for training (cuda/cpu)')
    parser.add_argument('--seed', default=42, type=int,
                        help='Random seed for reproducibility')
    parser.add_argument('--resume', default='',
                        help='Path to checkpoint for resuming training')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='Start epoch number')
    parser.add_argument('--num_workers', default=8, type=int,
                        help='Number of data loading workers')
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for efficient GPU transfer')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # Distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='Number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='URL for distributed training setup')

    return parser


def is_valid_file_fn(path_: str) -> bool:
    """
    Check if file is a valid numpy array file.
    
    Args:
        path_: File path to check
        
    Returns:
        bool: True if file is valid numpy array
    """
    return path_.endswith('.npy')


def load_medical_image(path_: str) -> Image.Image:
    """
    Load medical image from numpy array file.
    
    Args:
        path_: Path to numpy array file
        
    Returns:
        PIL.Image: Loaded medical image
    """
    try:
        # Load numpy array and handle different formats
        image_np = np.load(path_)
        
        # Handle multi-channel images (take first channel for grayscale)
        if len(image_np.shape) == 3:
            image_np = image_np[:, :, 0]
        
        # Ensure float32 format
        image_np = np.float32(image_np)
        
        # Convert to PIL Image
        img = Image.fromarray(image_np)
        return img
        
    except Exception as e:
        print(f"Error loading image {path_}: {e}")
        raise


def main(args):
    """
    Main training function for MAE pretraining.
    
    Args:
        args: Command line arguments
    """
    # Initialize distributed training
    misc.init_distributed_mode(args)

    print('Job directory: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("Arguments:\n{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # Set seeds for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Enable cudnn benchmark for consistent input sizes
    cudnn.benchmark = True

    # Define data augmentation pipeline for medical images
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.8, 1.0), interpolation=3),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        # Note: Normalization parameters should be computed from your specific dataset
        # transforms.Normalize(mean=[0.5], std=[0.5])  # Uncomment and adjust as needed
    ])
    
    # Validate data path
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"Data path does not exist: {args.data_path}")
    
    # Create dataset
    dataset_train = datasets.ImageFolder(
        args.data_path, 
        transform=transform_train, 
        loader=load_medical_image, 
        is_valid_file=is_valid_file_fn
    )
    
    print(f"Training dataset: {len(dataset_train)} samples")

    # Setup distributed sampling
    if args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print(f"Distributed sampler: {sampler_train}")
    else:
        global_rank = 0
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        print(f"Random sampler: {sampler_train}")

    # Setup logging
    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    # Create data loader
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, 
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    # Initialize model
    model = models_mae.__dict__[args.model](
        norm_pix_loss=args.norm_pix_loss,
        apply_loss_on_unmasked=args.apply_loss_on_unmasked,
        img_size=args.img_size,
        patch_size=args.patch_size
    )
    
    model.to(device)
    model_without_ddp = model
    print(f"Model architecture:\n{model_without_ddp}")

    # Calculate effective batch size and learning rate
    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    
    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256

    print(f"Base lr: {args.lr * 256 / eff_batch_size:.2e}")
    print(f"Actual lr: {args.lr:.2e}")
    print(f"Accumulate grad iterations: {args.accum_iter}")
    print(f"Effective batch size: {eff_batch_size}")

    # Setup distributed training
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True
        )
        model_without_ddp = model.module
    
    # Setup optimizer with weight decay
    param_groups = optim_factory.add_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(f"Optimizer: {optimizer}")
    
    # Setup loss scaler for mixed precision training
    loss_scaler = NativeScaler()

    # Load checkpoint if resuming
    misc.load_model(
        args=args, 
        model_without_ddp=model_without_ddp, 
        optimizer=optimizer, 
        loss_scaler=loss_scaler
    )

    print(f"Starting training for {args.epochs} epochs")
    start_time = time.time()
    
    # Training loop
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
            
        # Train one epoch
        train_stats = train_one_epoch(
            model, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            log_writer=log_writer,
            args=args
        )
        
        # Save checkpoint periodically
        if args.output_dir and (epoch % 50 == 0 or epoch + 1 == args.epochs):
            misc.save_model(
                args=args, 
                model=model, 
                model_without_ddp=model_without_ddp, 
                optimizer=optimizer,
                loss_scaler=loss_scaler, 
                epoch=epoch
            )

        # Log training statistics
        log_stats = {
            **{f'train_{k}': v for k, v in train_stats.items()},
            'epoch': epoch,
        }

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "training_log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    # Training completed
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print(f'Training completed in {total_time_str}')


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    
    # Create output directory
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    main(args)
