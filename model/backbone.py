"""
Lightweight Feature Extraction Backbone
Compatible with XFeat pretrained weights for faster convergence

Design principles:
- Architecture identical to XFeat for weight compatibility
- Early downsampling to reduce computation
- Multi-scale feature fusion
- Compact feature dimension (64D)
- Grayscale input (1 channel) for speed
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicLayer(nn.Module):
    """
    Basic Convolutional Layer: Conv2d -> BatchNorm -> ReLU
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, 
                 stride=1, padding=1, dilation=1, bias=False):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, 
                      padding=padding, stride=stride, dilation=dilation, bias=bias),
            nn.BatchNorm2d(out_channels, affine=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layer(x)


class XFeatBackbone(nn.Module):
    """
    Feature Extraction Backbone - XFeat Compatible
    
    Architecture identical to XFeat for pretrained weight loading:
    - Input: (B, 1, H, W) grayscale image
    - Output: (B, 64, H/8, W/8) dense feature map
    
    Total params: ~150K
    
    Can load XFeat pretrained weights for faster convergence.
    """
    
    def __init__(self, feat_dim=64):
        super().__init__()
        
        self.feat_dim = feat_dim
        
        # Input normalization
        self.norm = nn.InstanceNorm2d(1, affine=False)
        
        # Skip connection for preserving low-level features
        self.skip1 = nn.Sequential(
            nn.AvgPool2d(4, stride=4),
            nn.Conv2d(1, 24, 1, stride=1, padding=0)
        )
        
        # Block 1: High resolution, shallow (stride 4 total)
        self.block1 = nn.Sequential(
            BasicLayer(1, 4, stride=1),
            BasicLayer(4, 8, stride=2),
            BasicLayer(8, 8, stride=1),
            BasicLayer(8, 24, stride=2),
        )
        
        # Block 2: Medium resolution
        self.block2 = nn.Sequential(
            BasicLayer(24, 24, stride=1),
            BasicLayer(24, 24, stride=1),
        )
        
        # Block 3: Lower resolution (stride 8 total)
        self.block3 = nn.Sequential(
            BasicLayer(24, 64, stride=2),
            BasicLayer(64, 64, stride=1),
            BasicLayer(64, 64, kernel_size=1, padding=0),
        )
        
        # Block 4: Even lower (stride 16 total)
        self.block4 = nn.Sequential(
            BasicLayer(64, 64, stride=2),
            BasicLayer(64, 64, stride=1),
            BasicLayer(64, 64, stride=1),
        )
        
        # Block 5: Deepest features (stride 32 total)
        self.block5 = nn.Sequential(
            BasicLayer(64, 128, stride=2),
            BasicLayer(128, 128, stride=1),
            BasicLayer(128, 128, stride=1),
            BasicLayer(128, 64, kernel_size=1, padding=0),
        )
        
        # Feature fusion
        self.block_fusion = nn.Sequential(
            BasicLayer(64, 64, stride=1),
            BasicLayer(64, 64, stride=1),
            nn.Conv2d(64, feat_dim, 1, padding=0)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                    
    def forward(self, x):
        """
        Input: x - (B, 1, H, W) grayscale image
        Output: feats - (B, 64, H/8, W/8) dense features
        """
        # Normalize
        x = self.norm(x)
        
        # Multi-scale feature extraction
        x1 = self.block1(x)
        x2 = self.block2(x1 + self.skip1(x))
        x3 = self.block3(x2)
        x4 = self.block4(x3)
        x5 = self.block5(x4)
        
        # Multi-scale fusion at 1/8 resolution
        target_h, target_w = x3.size(-2), x3.size(-1)
        x4_up = F.interpolate(x4, size=(target_h, target_w), 
                              mode='bilinear', align_corners=False)
        x5_up = F.interpolate(x5, size=(target_h, target_w), 
                              mode='bilinear', align_corners=False)
        
        # Fuse features
        feats = self.block_fusion(x3 + x4_up + x5_up)
        
        return feats
    
    def load_xfeat_weights(self, xfeat_path, strict=False):
        """
        Load pretrained XFeat weights for faster convergence
        
        Args:
            xfeat_path: Path to xfeat.pt weights file
            strict: If True, raise error on missing/unexpected keys
            
        Returns:
            Tuple of (matched_keys, missing_keys, unexpected_keys)
        """
        # Load XFeat weights
        xfeat_state = torch.load(xfeat_path, map_location='cpu')
        
        # Filter to only backbone-related keys
        backbone_keys = [
            'skip1', 'block1', 'block2', 'block3', 
            'block4', 'block5', 'block_fusion'
        ]
        
        filtered_state = {}
        for key, value in xfeat_state.items():
            # Check if key belongs to backbone
            if any(key.startswith(bk) for bk in backbone_keys):
                filtered_state[key] = value
        
        # Get current model state
        model_state = self.state_dict()
        
        # Find matching keys
        matched_keys = []
        missing_keys = []
        unexpected_keys = []
        
        for key in filtered_state:
            if key in model_state:
                if filtered_state[key].shape == model_state[key].shape:
                    matched_keys.append(key)
                else:
                    # Shape mismatch - likely due to different config
                    unexpected_keys.append(f"{key} (shape mismatch: {filtered_state[key].shape} vs {model_state[key].shape})")
            else:
                unexpected_keys.append(key)
        
        for key in model_state:
            if key not in filtered_state:
                missing_keys.append(key)
        
        # Load matched weights
        load_state = {k: filtered_state[k] for k in matched_keys}
        self.load_state_dict(load_state, strict=False)
        
        print(f"Loaded {len(matched_keys)} weights from XFeat")
        if missing_keys:
            print(f"Missing keys ({len(missing_keys)}): {missing_keys[:5]}...")
        if unexpected_keys:
            print(f"Unexpected keys ({len(unexpected_keys)}): {unexpected_keys[:5]}...")
            
        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(f"Strict mode: missing {len(missing_keys)}, unexpected {len(unexpected_keys)} keys")
        
        return matched_keys, missing_keys, unexpected_keys


def count_parameters(model):
    """Count total and trainable parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# Alias for backward compatibility
LightweightBackbone = XFeatBackbone


if __name__ == '__main__':
    import os
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.randn(2, 1, 256, 256).to(device)  # Grayscale input
    
    print("=" * 60)
    print("XFeat-Compatible Backbone Test")
    print("=" * 60)
    
    model = XFeatBackbone().to(device)
    out = model(x)
    total, trainable = count_parameters(model)
    
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {total:,} total, {trainable:,} trainable")
    
    # Test XFeat weight loading
    xfeat_path = '/home/wy/model_pipeline/match/weights/xfeat.pt'
    if os.path.exists(xfeat_path):
        print("\n" + "=" * 60)
        print("Loading XFeat pretrained weights...")
        print("=" * 60)
        matched, missing, unexpected = model.load_xfeat_weights(xfeat_path)
        print(f"\nSuccessfully loaded {len(matched)} / {len(matched) + len(missing)} backbone weights")
    else:
        print(f"\nXFeat weights not found at: {xfeat_path}")
