"""
Lightweight End-to-End Deep Homography Estimation
XFeat-compatible backbone with pretrained weight support
"""

from .backbone import XFeatBackbone, LightweightBackbone  # LightweightBackbone is alias
from .homography_net import HomographyNet, IterativeHomographyNet
from .losses import HomographyLoss, corner_loss, photometric_loss

__all__ = [
    'XFeatBackbone',
    'LightweightBackbone',  # Alias for backward compatibility
    'HomographyNet',
    'IterativeHomographyNet', 
    'HomographyLoss',
    'corner_loss',
    'photometric_loss'
]

