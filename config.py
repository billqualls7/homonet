"""
Configuration for Homography Estimation

Contains default configurations for:
- Model architecture
- Training parameters
- Data augmentation
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    
    # Backbone
    backbone: str = 'lightweight'  # 'lightweight' or 'tiny'
    feat_dim: int = 64
    
    # Head
    head_type: str = 'attention'  # 'simple' or 'attention'
    hidden_dim: int = 128
    
    # Iterative refinement
    iterative: bool = False
    num_iterations: int = 2
    
    # Pretrained weights
    pretrained_backbone: Optional[str] = None


@dataclass
class TrainingConfig:
    """Training configuration"""
    
    # Data
    img_size: Tuple[int, int] = (256, 256)
    batch_size: int = 32
    num_workers: int = 4
    
    # Homography generation
    difficulty: float = 0.3
    perturbation: int = 32
    homography_type: str = 'random'  # 'random' or '4point'
    
    # Augmentation
    photometric_aug: bool = True
    
    # Optimizer
    lr: float = 1e-4
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-4
    
    # Scheduler
    scheduler: str = 'cosine'  # 'cosine' or 'step'
    warmup_epochs: int = 5
    
    # Training
    epochs: int = 100
    grad_clip: float = 1.0
    
    # Loss weights
    corner_weight: float = 1.0
    param_weight: float = 0.1
    photo_weight: float = 0.0
    
    # Checkpoint
    save_freq: int = 10
    val_freq: int = 1


@dataclass
class DataConfig:
    """Data configuration"""
    
    # Paths
    train_dir: Optional[str] = None  # None for synthetic
    val_dir: Optional[str] = None
    
    # Synthetic data
    use_synthetic: bool = True
    num_synthetic_samples: int = 10000
    
    # Image settings
    img_size: Tuple[int, int] = (256, 256)
    crop_border: float = 0.1
    max_images: Optional[int] = None


@dataclass
class Config:
    """Full configuration"""
    
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    # Paths
    save_dir: str = 'checkpoints'
    log_dir: str = 'logs'
    
    # Device
    device: str = 'cuda'
    seed: int = 42


# Preset configurations
def get_lightweight_config():
    """Lightweight configuration for fast inference"""
    return Config(
        model=ModelConfig(
            backbone='tiny',
            head_type='simple',
            hidden_dim=64
        ),
        training=TrainingConfig(
            batch_size=64,
            epochs=50
        )
    )


def get_accurate_config():
    """Accurate configuration for best results"""
    return Config(
        model=ModelConfig(
            backbone='lightweight',
            head_type='attention',
            hidden_dim=128,
            iterative=True,
            num_iterations=3
        ),
        training=TrainingConfig(
            batch_size=16,
            epochs=200,
            lr=5e-5
        )
    )


def get_default_config():
    """Default balanced configuration"""
    return Config()


if __name__ == '__main__':
    # Print default config
    config = get_default_config()
    print("Default Configuration:")
    print(f"  Model: {config.model}")
    print(f"  Training: {config.training}")
    print(f"  Data: {config.data}")

