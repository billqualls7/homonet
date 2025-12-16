"""
End-to-End Deep Homography Estimation Network

Architecture:
1. Shared lightweight backbone for feature extraction
2. Correlation/Attention module for feature comparison
3. Lightweight regression head for homography parameters

Design principles:
- Lightweight: < 500K parameters
- Fast: Real-time inference on CPU
- Accurate: Multi-scale features + iterative refinement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .backbone import XFeatBackbone


class CorrelationModule(nn.Module):
    """
    Lightweight correlation module for computing feature similarity
    """
    def __init__(self, feat_dim=64):
        super().__init__()
        self.feat_dim = feat_dim
        
        # Lightweight projection
        self.proj_q = nn.Conv2d(feat_dim, feat_dim, 1, bias=False)
        self.proj_k = nn.Conv2d(feat_dim, feat_dim, 1, bias=False)
        
    def forward(self, feat1, feat2):
        """
        Compute correlation between feature maps
        Input: feat1, feat2 - (B, C, H, W)
        Output: corr_feat - (B, C, H, W) correlation-weighted features
        """
        B, C, H, W = feat1.shape
        
        q = self.proj_q(feat1).view(B, C, -1)  # (B, C, H*W)
        k = self.proj_k(feat2).view(B, C, -1)  # (B, C, H*W)
        v = feat2.view(B, C, -1)  # (B, C, H*W)
        
        # Compute attention weights
        attn = torch.bmm(q.transpose(1, 2), k) / (C ** 0.5)  # (B, H*W, H*W)
        attn = F.softmax(attn, dim=-1)
        
        # Apply attention
        out = torch.bmm(v, attn.transpose(1, 2))  # (B, C, H*W)
        out = out.view(B, C, H, W)
        
        return out


class LightweightAttention(nn.Module):
    """
    Lightweight cross-attention for feature comparison
    Uses linear attention for O(n) complexity
    """
    def __init__(self, feat_dim=64, num_heads=4):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_heads = num_heads
        self.head_dim = feat_dim // num_heads
        
        self.q_proj = nn.Linear(feat_dim, feat_dim, bias=False)
        self.k_proj = nn.Linear(feat_dim, feat_dim, bias=False)
        self.v_proj = nn.Linear(feat_dim, feat_dim, bias=False)
        self.out_proj = nn.Linear(feat_dim, feat_dim)
        
    def forward(self, feat1, feat2):
        """
        Cross-attention: query from feat1, key/value from feat2
        Input: feat1, feat2 - (B, C, H, W)
        Output: out - (B, C, H, W)
        """
        B, C, H, W = feat1.shape
        
        # Reshape to (B, H*W, C)
        f1 = feat1.view(B, C, -1).transpose(1, 2)
        f2 = feat2.view(B, C, -1).transpose(1, 2)
        
        # Project
        q = self.q_proj(f1).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(f2).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(f2).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, -1, C)
        out = self.out_proj(out)
        
        return out.transpose(1, 2).view(B, C, H, W)


class HomographyHead(nn.Module):
    """
    Lightweight head for regressing 8 homography parameters
    """
    def __init__(self, feat_dim=64, hidden_dim=128):
        super().__init__()
        
        # Feature aggregation with progressive downsampling
        self.conv_layers = nn.Sequential(
            nn.Conv2d(feat_dim * 2, hidden_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        
        # Regression MLP
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 8)
        )
        
        # Initialize last layer with zeros for stable training
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)
        
    def forward(self, feat1, feat2):
        """
        Input: feat1, feat2 - (B, C, H, W)
        Output: delta_h - (B, 8) homography parameters
        """
        # Concatenate features
        x = torch.cat([feat1, feat2], dim=1)
        
        # Progressive downsampling
        x = self.conv_layers(x)
        
        # Global pooling
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        
        # Regress parameters
        delta_h = self.fc(x)
        
        return delta_h


class AttentionHomographyHead(nn.Module):
    """
    Attention-based homography head with better feature aggregation
    """
    def __init__(self, feat_dim=64, hidden_dim=128, num_heads=4):
        super().__init__()
        
        # Cross-attention
        self.cross_attn = LightweightAttention(feat_dim, num_heads)
        
        # Feature aggregation
        self.aggregator = nn.Sequential(
            nn.Conv2d(feat_dim, hidden_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        
        # Regression
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 8)
        )
        
        nn.init.zeros_(self.regressor[-1].weight)
        nn.init.zeros_(self.regressor[-1].bias)
        
    def forward(self, feat1, feat2):
        # Cross-attention
        attn_feat = self.cross_attn(feat1, feat2)
        
        # Difference feature
        diff = feat1 - attn_feat
        
        # Aggregate and regress
        x = self.aggregator(diff)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        delta_h = self.regressor(x)
        
        return delta_h


class HomographyNet(nn.Module):
    """
    End-to-End Homography Estimation Network
    
    Architecture:
    - Shared backbone for feature extraction
    - Attention-based feature comparison
    - Lightweight regression head
    
    Homography parameterization:
    H = I + delta_H, where delta_H is from 8 parameters
    
    Note: 
    - Input: Grayscale images (1 channel) for maximum speed
    - Supports loading XFeat pretrained weights for faster convergence
    """
    
    def __init__(self, 
                 backbone='xfeat',         # Only 'xfeat' supported
                 head_type='attention',    # 'simple' or 'attention'
                 feat_dim=64,
                 hidden_dim=128,
                 xfeat_pretrained=None):   # Path to xfeat.pt for pretrained weights
        super().__init__()
        
        # Feature extraction backbone (XFeat-compatible)
        self.backbone = XFeatBackbone(feat_dim=feat_dim)
        
        # Load XFeat pretrained weights if provided
        if xfeat_pretrained is not None:
            print(f"Loading XFeat pretrained weights from: {xfeat_pretrained}")
            self.backbone.load_xfeat_weights(xfeat_pretrained)
        
        # Homography regression head
        if head_type == 'simple':
            self.head = HomographyHead(feat_dim, hidden_dim)
        elif head_type == 'attention':
            self.head = AttentionHomographyHead(feat_dim, hidden_dim)
        else:
            raise ValueError(f"Unknown head type: {head_type}")
        
        self.feat_dim = feat_dim
        
    def extract_features(self, x):
        """Extract and normalize features"""
        feats = self.backbone(x)
        feats = F.normalize(feats, dim=1)
        return feats
    
    def delta_to_homography(self, delta_h):
        """
        Convert 8 parameters to 3x3 homography matrix
        
        Parameterization:
        H = [[1+d0, d1, d2],
             [d3, 1+d4, d5],
             [d6, d7, 1]]
        """
        B = delta_h.shape[0]
        device = delta_h.device
        
        H = torch.eye(3, device=device).unsqueeze(0).repeat(B, 1, 1)
        
        H[:, 0, 0] += delta_h[:, 0]  # scale_x
        H[:, 0, 1] += delta_h[:, 1]  # shear_x
        H[:, 0, 2] += delta_h[:, 2]  # trans_x
        H[:, 1, 0] += delta_h[:, 3]  # shear_y
        H[:, 1, 1] += delta_h[:, 4]  # scale_y
        H[:, 1, 2] += delta_h[:, 5]  # trans_y
        H[:, 2, 0] += delta_h[:, 6]  # perspective_0
        H[:, 2, 1] += delta_h[:, 7]  # perspective_1
        
        return H
    
    def forward(self, img1, img2, return_features=False):
        """
        Forward pass
        
        Input:
            img1 - (B, 1, H, W) source grayscale image
            img2 - (B, 1, H, W) target grayscale image
            Note: Network expects grayscale input (1 channel) for maximum speed
                  RGB->grayscale conversion should be done in preprocessing
        Output:
            H - (B, 3, 3) homography matrix
            delta_h - (B, 8) raw parameters
        """
        # Extract features (expects grayscale input)
        feat1 = self.extract_features(img1)
        feat2 = self.extract_features(img2)
        
        # Regress homography
        delta_h = self.head(feat1, feat2)
        
        # Convert to matrix
        H = self.delta_to_homography(delta_h)
        
        if return_features:
            return H, delta_h, feat1, feat2
        
        return H, delta_h
    
    def get_param_groups(self, lr_backbone=1e-4, lr_head=1e-3):
        """Get parameter groups with different learning rates"""
        return [
            {'params': self.backbone.parameters(), 'lr': lr_backbone},
            {'params': self.head.parameters(), 'lr': lr_head}
        ]


class IterativeHomographyNet(HomographyNet):
    """
    Iterative refinement version for better accuracy
    Predicts homography in multiple stages
    """
    
    def __init__(self,
                 num_iterations=2,
                 feat_dim=64,
                 hidden_dim=128,
                 xfeat_pretrained=None):
        super().__init__(
            head_type='attention',
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            xfeat_pretrained=xfeat_pretrained
        )
        
        self.num_iterations = num_iterations
        
        # Additional refinement heads
        self.refinement_heads = nn.ModuleList([
            AttentionHomographyHead(feat_dim, hidden_dim)
            for _ in range(num_iterations - 1)
        ])
        
    def warp_features(self, feat, H):
        """Warp features using homography"""
        B, C, H_f, W_f = feat.shape
        device = feat.device
        
        # Create normalized grid
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, H_f, device=device),
            torch.linspace(-1, 1, W_f, device=device),
            indexing='ij'
        )
        grid = torch.stack([x, y, torch.ones_like(x)], dim=-1)  # (H, W, 3)
        grid = grid.view(1, -1, 3).expand(B, -1, -1)  # (B, H*W, 3)
        
        # Apply inverse homography
        H_inv = torch.inverse(H)
        warped = torch.bmm(grid, H_inv.transpose(1, 2))
        warped = warped[..., :2] / (warped[..., 2:3] + 1e-8)
        warped = warped.view(B, H_f, W_f, 2)
        
        # Grid sample
        warped_feat = F.grid_sample(feat, warped, mode='bilinear',
                                    padding_mode='zeros', align_corners=True)
        
        return warped_feat
    
    def forward(self, img1, img2, return_intermediate=False, return_features=False):
        """
        Iterative homography estimation
        """
        # Extract features
        feat1 = self.extract_features(img1)
        feat2 = self.extract_features(img2)
        
        # Initial estimation
        delta_h = self.head(feat1, feat2)
        H = self.delta_to_homography(delta_h)
        
        delta_h_list = [delta_h]
        H_list = [H]
        
        # Iterative refinement
        for head in self.refinement_heads:
            # Warp feat2 with current estimate
            feat2_warped = self.warp_features(feat2, H)
            
            # Predict residual
            delta_h_refine = head(feat1, feat2_warped)
            H_refine = self.delta_to_homography(delta_h_refine)
            
            # Compose
            H = torch.bmm(H_refine, H)
            
            delta_h_list.append(delta_h_refine)
            H_list.append(H)
        
        if return_features:
            if return_intermediate:
                return H, delta_h_list, H_list, feat1, feat2
            return H, delta_h_list[-1], feat1, feat2
        
        if return_intermediate:
            return H, delta_h_list, H_list
        
        return H, delta_h_list[-1]


def count_parameters(model):
    """Count parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test images (grayscale, 1 channel)
    img1 = torch.randn(2, 1, 256, 256).to(device)
    img2 = torch.randn(2, 1, 256, 256).to(device)
    
    print("=" * 60)
    print("HomographyNet (Lightweight backbone + Attention head):")
    print("  Input: Grayscale (1 channel)")
    model = HomographyNet(
        backbone='lightweight',
        head_type='attention',
        feat_dim=64,
        hidden_dim=128
    ).to(device)
    
    H, delta_h = model(img1, img2)
    total, trainable = count_parameters(model)
    
    print(f"  Input shape: {img1.shape}")
    print(f"  H shape: {H.shape}")
    print(f"  delta_h shape: {delta_h.shape}")
    print(f"  Parameters: {total:,} total, {trainable:,} trainable")
    print(f"  H[0]:\n{H[0]}")
    
    print("\n" + "=" * 60)
    print("HomographyNet (Simple head):")
    model = HomographyNet(
        head_type='simple',
        feat_dim=64,
        hidden_dim=128
    ).to(device)
    
    H, delta_h = model(img1, img2)
    total, trainable = count_parameters(model)
    print(f"  Parameters: {total:,} total, {trainable:,} trainable")
    
    print("\n" + "=" * 60)
    print("IterativeHomographyNet (2 iterations):")
    model = IterativeHomographyNet(
        num_iterations=2,
        feat_dim=64,
        hidden_dim=128
    ).to(device)
    
    H, delta_h = model(img1, img2)
    total, trainable = count_parameters(model)
    print(f"  Parameters: {total:,} total, {trainable:,} trainable")
    
    # Test XFeat weight loading
    import os
    xfeat_path = '/home/wy/model_pipeline/match/weights/xfeat.pt'
    if os.path.exists(xfeat_path):
        print("\n" + "=" * 60)
        print("HomographyNet with XFeat pretrained weights:")
        model = HomographyNet(
            head_type='attention',
            xfeat_pretrained=xfeat_path
        ).to(device)
        total, trainable = count_parameters(model)
        print(f"  Parameters: {total:,} total, {trainable:,} trainable")
    
    # Benchmark speed
    print("\n" + "=" * 60)
    print("Speed benchmark (256x256 grayscale, CPU):")
    model = HomographyNet(head_type='simple').cpu()
    model.eval()
    img1_cpu = torch.randn(1, 1, 256, 256)  # Single grayscale image
    img2_cpu = torch.randn(1, 1, 256, 256)
    
    import time
    with torch.no_grad():
        # Warmup
        for _ in range(10):
            _ = model(img1_cpu, img2_cpu)
        
        # Benchmark
        start = time.time()
        for _ in range(100):
            _ = model(img1_cpu, img2_cpu)
        elapsed = time.time() - start
        
    print(f"  Average time: {elapsed/100*1000:.2f} ms")
    print(f"  FPS: {100/elapsed:.1f}")

