#!/usr/bin/env python3
"""
Medical Anomaly Detection - Configuration Settings

This module contains configuration settings and hyperparameters
for the medical anomaly detection framework.

Author: Medical AI Research Team
License: MIT
"""

import os
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration class for medical anomaly detection."""
    
    # Project paths
    PROJECT_ROOT = Path(__file__).parent
    DATA_ROOT = PROJECT_ROOT / "data"
    CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
    LOGS_DIR = PROJECT_ROOT / "logs"
    RESULTS_DIR = PROJECT_ROOT / "results"
    
    # Model configurations
    MODEL_CONFIGS = {
        'mae_vit_base_patch16': {
            'embed_dim': 768,
            'depth': 12,
            'num_heads': 12,
            'decoder_embed_dim': 512,
            'decoder_depth': 8,
            'decoder_num_heads': 16,
            'mlp_ratio': 4.0,
        },
        'mae_vit_large_patch16': {
            'embed_dim': 1024,
            'depth': 24,
            'num_heads': 16,
            'decoder_embed_dim': 512,
            'decoder_depth': 8,
            'decoder_num_heads': 16,
            'mlp_ratio': 4.0,
        },
        'mae_vit_huge_patch14': {
            'embed_dim': 1280,
            'depth': 32,
            'num_heads': 16,
            'decoder_embed_dim': 512,
            'decoder_depth': 8,
            'decoder_num_heads': 16,
            'mlp_ratio': 4.0,
        }
    }
    
    # Training hyperparameters
    TRAINING_DEFAULTS = {
        'batch_size': 128,
        'epochs': 1600,
        'warmup_epochs': 40,
        'base_lr': 1.5e-4,
        'weight_decay': 0.05,
        'mask_ratio': 0.75,
        'img_size': 224,
        'patch_size': 16,
        'num_workers': 8,
    }
    
    # Dataset configurations
    DATASET_CONFIGS = {
        'brats2020': {
            'name': 'BraTS2020',
            'channels': 1,
            'img_size': 224,
            'normalization': {'mean': [0.5], 'std': [0.5]},
            'file_extension': '.npy',
        },
        'luna16': {
            'name': 'LUNA16',
            'channels': 1,
            'img_size': 64,
            'normalization': {'mean': [0.5], 'std': [0.5]},
            'file_extension': '.npy',
        }
    }
    
    # Evaluation metrics
    METRICS = [
        'auroc',
        'auprc',
        'accuracy',
        'precision',
        'recall',
        'f1_score'
    ]
    
    @classmethod
    def create_directories(cls) -> None:
        """Create necessary project directories."""
        directories = [
            cls.DATA_ROOT,
            cls.CHECKPOINTS_DIR,
            cls.LOGS_DIR,
            cls.RESULTS_DIR,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_model_config(cls, model_name: str) -> Dict[str, Any]:
        """Get configuration for a specific model."""
        if model_name not in cls.MODEL_CONFIGS:
            raise ValueError(f"Unknown model: {model_name}")
        return cls.MODEL_CONFIGS[model_name]
    
    @classmethod
    def get_dataset_config(cls, dataset_name: str) -> Dict[str, Any]:
        """Get configuration for a specific dataset."""
        if dataset_name not in cls.DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        return cls.DATASET_CONFIGS[dataset_name]


# Create directories on import
Config.create_directories()