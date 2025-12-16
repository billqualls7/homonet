"""
Loss functions for Homography Estimation

Includes:
- Corner loss: Error at image corners (main supervision)
- Robust corner loss: Huber-style robust loss
- Parameter loss: Direct regression loss on 8 parameters
- Photometric loss: Image reconstruction loss
- XFeat supervision loss: Use XFeat features + MAGSAC as teacher
- Feature consistency loss: Ensure warped features match
- Combined loss: Weighted combination
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2


def corner_loss(H_pred, H_gt, img_size=(128, 128)):
    """
    Corner error loss - measures error at 4 image corners
    
    This is the most interpretable loss for homography estimation.
    
    Input:
        H_pred - (B, 3, 3) predicted homography
        H_gt - (B, 3, 3) ground truth homography
        img_size - (H, W) image size for pixel error computation
    Output:
        loss - scalar, mean corner error in pixels
    """
    B = H_pred.shape[0]
    device = H_pred.device
    h, w = img_size
    
    # Define 4 corners in normalized coordinates [-1, 1]
    corners = torch.tensor([
        [-1, -1, 1],  # top-left
        [1, -1, 1],   # top-right
        [1, 1, 1],    # bottom-right
        [-1, 1, 1]    # bottom-left
    ], dtype=torch.float32, device=device)
    
    corners = corners.unsqueeze(0).expand(B, -1, -1)  # (B, 4, 3)
    
    # Transform with predicted H
    corners_pred = torch.bmm(corners, H_pred.transpose(1, 2))
    corners_pred = corners_pred[..., :2] / (corners_pred[..., 2:3] + 1e-8)
    
    # Transform with GT H
    corners_gt = torch.bmm(corners, H_gt.transpose(1, 2))
    corners_gt = corners_gt[..., :2] / (corners_gt[..., 2:3] + 1e-8)
    
    # Compute L2 error in pixel space
    scale = torch.tensor([w/2, h/2], device=device)
    error = (corners_pred - corners_gt) * scale
    error = torch.sqrt((error ** 2).sum(-1) + 1e-8)  # (B, 4)
    
    return error.mean()


def robust_corner_loss(H_pred, H_gt, img_size=(128, 128), delta=5.0):
    """
    Robust corner loss using Huber loss formulation
    
    Reduces sensitivity to outliers/difficult cases while maintaining
    good gradient for small errors.
    
    Input:
        H_pred - (B, 3, 3) predicted homography
        H_gt - (B, 3, 3) ground truth homography
        img_size - (H, W) image size for pixel error computation
        delta - threshold for switching between L1 and L2
    Output:
        loss - scalar, robust corner error
    """
    B = H_pred.shape[0]
    device = H_pred.device
    h, w = img_size
    
    # Define 4 corners in normalized coordinates [-1, 1]
    corners = torch.tensor([
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
    ], dtype=torch.float32, device=device).unsqueeze(0).expand(B, -1, -1)
    
    # Transform with predicted H
    corners_pred = torch.bmm(corners, H_pred.transpose(1, 2))
    corners_pred = corners_pred[..., :2] / (corners_pred[..., 2:3] + 1e-8)
    
    # Transform with GT H
    corners_gt = torch.bmm(corners, H_gt.transpose(1, 2))
    corners_gt = corners_gt[..., :2] / (corners_gt[..., 2:3] + 1e-8)
    
    # Compute error in pixel space
    scale = torch.tensor([w/2, h/2], device=device)
    error = (corners_pred - corners_gt) * scale
    error = torch.sqrt((error ** 2).sum(-1) + 1e-8)  # (B, 4)
    
    # Huber loss
    loss = torch.where(
        error < delta,
        0.5 * error ** 2,
        delta * (error - 0.5 * delta)
    )
    
    return loss.mean()


def mace_loss(H_pred, H_gt, img_size=(128, 128)):
    """
    Mean Average Corner Error (MACE)
    Same as corner_loss but returns per-sample error for evaluation
    """
    B = H_pred.shape[0]
    device = H_pred.device
    h, w = img_size
    
    corners = torch.tensor([
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
    ], dtype=torch.float32, device=device).unsqueeze(0).expand(B, -1, -1)
    
    corners_pred = torch.bmm(corners, H_pred.transpose(1, 2))
    corners_pred = corners_pred[..., :2] / (corners_pred[..., 2:3] + 1e-8)
    
    corners_gt = torch.bmm(corners, H_gt.transpose(1, 2))
    corners_gt = corners_gt[..., :2] / (corners_gt[..., 2:3] + 1e-8)
    
    scale = torch.tensor([w/2, h/2], device=device)
    error = (corners_pred - corners_gt) * scale
    error = torch.sqrt((error ** 2).sum(-1) + 1e-8)
    
    # Return mean error per sample
    return error.mean(dim=1)  # (B,)


def parameter_loss(delta_h_pred, delta_h_gt, loss_type='smooth_l1'):
    """
    Direct parameter regression loss
    
    Input:
        delta_h_pred - (B, 8) predicted parameters
        delta_h_gt - (B, 8) ground truth parameters
        loss_type - 'l1', 'l2', 'smooth_l1'
    """
    if loss_type == 'l1':
        return F.l1_loss(delta_h_pred, delta_h_gt)
    elif loss_type == 'l2' or loss_type == 'mse':
        return F.mse_loss(delta_h_pred, delta_h_gt)
    elif loss_type == 'smooth_l1':
        return F.smooth_l1_loss(delta_h_pred, delta_h_gt)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def photometric_loss(img1, img2, H_pred, mask=None):
    """
    Photometric consistency loss
    Warp img2 to img1 using H and compare
    
    Input:
        img1 - (B, C, H, W) source image
        img2 - (B, C, H, W) target image
        H_pred - (B, 3, 3) predicted homography (img1 -> img2)
        mask - (B, H, W) optional mask for valid regions
    """
    B, C, H, W = img1.shape
    device = img1.device
    
    # Create grid
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, H, device=device),
        torch.linspace(-1, 1, W, device=device),
        indexing='ij'
    )
    grid = torch.stack([x, y, torch.ones_like(x)], dim=-1)
    grid = grid.view(1, -1, 3).expand(B, -1, -1)  # (B, H*W, 3)
    
    # Apply inverse H to get sampling grid
    H_inv = torch.inverse(H_pred)
    warped_grid = torch.bmm(grid, H_inv.transpose(1, 2))
    warped_grid = warped_grid[..., :2] / (warped_grid[..., 2:3] + 1e-8)
    warped_grid = warped_grid.view(B, H, W, 2)
    
    # Warp img2 to img1
    img2_warped = F.grid_sample(img2, warped_grid, mode='bilinear',
                                 padding_mode='zeros', align_corners=True)
    
    # Compute difference
    diff = (img1 - img2_warped).abs()
    
    if mask is not None:
        diff = diff * mask.unsqueeze(1)
        loss = diff.sum() / (mask.sum() * C + 1e-8)
    else:
        # Create validity mask from warped grid
        valid = (warped_grid.abs() <= 1).all(dim=-1, keepdim=True)
        valid = valid.permute(0, 3, 1, 2).expand_as(diff)
        diff = diff * valid.float()
        loss = diff.sum() / (valid.float().sum() + 1e-8)
    
    return loss


def grid_flow_loss(H_pred, H_gt, img_size=(128, 128)):
    """
    Grid-based flow loss: Compare dense flow fields induced by H_pred and H_gt
    
    More stable than corner loss for training as it uses all pixels.
    
    Input:
        H_pred - (B, 3, 3) predicted homography
        H_gt - (B, 3, 3) ground truth homography
        img_size - (H, W) image size
    Output:
        loss - scalar flow error
    """
    B = H_pred.shape[0]
    device = H_pred.device
    h, w = img_size
    
    # Create dense grid (8x8 or 16x16 for efficiency)
    grid_h, grid_w = min(16, h), min(16, w)
    
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, grid_h, device=device),
        torch.linspace(-1, 1, grid_w, device=device),
        indexing='ij'
    )
    grid = torch.stack([x, y, torch.ones_like(x)], dim=-1)
    grid = grid.view(1, -1, 3).expand(B, -1, -1)  # (B, grid_h*grid_w, 3)
    
    # Transform with predicted H
    grid_pred = torch.bmm(grid, H_pred.transpose(1, 2))
    grid_pred = grid_pred[..., :2] / (grid_pred[..., 2:3] + 1e-8)
    
    # Transform with GT H
    grid_gt = torch.bmm(grid, H_gt.transpose(1, 2))
    grid_gt = grid_gt[..., :2] / (grid_gt[..., 2:3] + 1e-8)
    
    # Compute flow error (in normalized coords, then scale to pixels)
    scale = torch.tensor([w/2, h/2], device=device)
    flow_error = (grid_pred - grid_gt) * scale  # (B, N, 2)
    
    # L2 norm of flow error
    loss = torch.sqrt((flow_error ** 2).sum(-1) + 1e-8).mean()
    
    return loss


class XFeatSupervisor:
    """
    XFeat-based supervision for homography estimation
    
    Uses XFeat to extract features and match, then uses MAGSAC to estimate H
    as a teacher signal for training.
    
    Key optimizations for training efficiency:
    1. Only compute on a subset of batches (prob parameter)
    2. Caches XFeat model
    3. Uses batch processing where possible
    """
    
    def __init__(self, xfeat_weights, device, top_k=2000, min_matches=8):
        """
        Args:
            xfeat_weights: Path to xfeat.pt
            device: torch device
            top_k: Max keypoints to extract
            min_matches: Minimum matches required for MAGSAC
        """
        self.device = device
        self.top_k = top_k
        self.min_matches = min_matches
        self.xfeat = None
        self.xfeat_weights = xfeat_weights
        
    def _load_xfeat(self):
        """Lazy load XFeat model"""
        if self.xfeat is None:
            import sys
            sys.path.insert(0, '/home/wy/model_pipeline/match/accelerated_features')
            from modules.xfeat import XFeat
            self.xfeat = XFeat(weights=self.xfeat_weights, top_k=self.top_k)
            self.xfeat.to(self.device)
            self.xfeat.eval()
            for p in self.xfeat.parameters():
                p.requires_grad = False
        return self.xfeat
    
    @torch.no_grad()
    def compute_H_magsac(self, img1, img2):
        """
        Compute homography using XFeat + MAGSAC
        
        Input:
            img1, img2 - (1, 1, H, W) grayscale images
        Output:
            H - (3, 3) numpy array or None if failed
            num_matches - number of inlier matches
        """
        xfeat = self._load_xfeat()
        
        # Convert to 3-channel for XFeat (expects grayscale or RGB)
        # XFeat handles 1-channel input, but let's ensure consistency
        img1_input = img1.expand(-1, 3, -1, -1) if img1.shape[1] == 1 else img1
        img2_input = img2.expand(-1, 3, -1, -1) if img2.shape[1] == 1 else img2
        
        try:
            # Extract and match features
            mkpts1, mkpts2 = xfeat.match_xfeat(img1_input, img2_input, min_cossim=0.8)
            
            if len(mkpts1) < self.min_matches:
                return None, len(mkpts1)
            
            # Compute homography using MAGSAC
            H, mask = cv2.findHomography(
                mkpts1, mkpts2, 
                cv2.USAC_MAGSAC,
                ransacReprojThreshold=3.0,
                maxIters=1000,
                confidence=0.999
            )
            
            if H is None:
                return None, len(mkpts1)
            
            num_inliers = mask.sum() if mask is not None else 0
            return H, num_inliers
            
        except Exception as e:
            return None, 0
    
    @torch.no_grad()
    def compute_supervision_loss(self, img1_batch, img2_batch, H_pred_batch, 
                                 img_size, prob=0.2):
        """
        Compute XFeat supervision loss for a batch
        
        Only computes on a subset of samples for efficiency.
        
        Args:
            img1_batch, img2_batch: (B, 1, H, W) image pairs
            H_pred_batch: (B, 3, 3) predicted homographies
            img_size: (H, W) image size
            prob: Probability to compute supervision for each sample
            
        Returns:
            loss: XFeat supervision loss (scalar)
            num_valid: Number of valid samples used
        """
        B = img1_batch.shape[0]
        device = img1_batch.device
        h, w = img_size
        
        losses = []
        num_valid = 0
        
        for i in range(B):
            # Randomly skip samples for efficiency
            if torch.rand(1).item() > prob:
                continue
                
            img1 = img1_batch[i:i+1]
            img2 = img2_batch[i:i+1]
            H_pred = H_pred_batch[i]
            
            # Get XFeat + MAGSAC estimate
            H_xfeat, num_matches = self.compute_H_magsac(img1, img2)
            
            if H_xfeat is None or num_matches < self.min_matches:
                continue
            
            # Convert to torch and normalized coordinates
            H_xfeat_torch = torch.from_numpy(H_xfeat).float().to(device)
            
            # Normalize H (pixel coords -> normalized coords)
            # H_pixel @ p_pixel = p'_pixel
            # We need to convert to normalized coords [-1, 1]
            S = torch.tensor([
                [2/w, 0, -1],
                [0, 2/h, -1],
                [0, 0, 1]
            ], dtype=torch.float32, device=device)
            S_inv = torch.tensor([
                [w/2, 0, w/2],
                [0, h/2, h/2],
                [0, 0, 1]
            ], dtype=torch.float32, device=device)
            
            # H_norm = S @ H_pixel @ S_inv
            H_xfeat_norm = S @ H_xfeat_torch @ S_inv
            H_xfeat_norm = H_xfeat_norm / H_xfeat_norm[2, 2]
            
            # Compute corner error between H_pred and H_xfeat
            corners = torch.tensor([
                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
            ], dtype=torch.float32, device=device)
            
            # Transform corners with H_pred
            corners_pred = (corners @ H_pred.T)
            corners_pred = corners_pred[:, :2] / (corners_pred[:, 2:3] + 1e-8)
            
            # Transform corners with H_xfeat
            corners_xfeat = (corners @ H_xfeat_norm.T)
            corners_xfeat = corners_xfeat[:, :2] / (corners_xfeat[:, 2:3] + 1e-8)
            
            # Compute error in pixel space
            scale = torch.tensor([w/2, h/2], device=device)
            error = (corners_pred - corners_xfeat) * scale
            error = torch.sqrt((error ** 2).sum(-1) + 1e-8)
            
            # Use Huber loss for robustness
            delta = 10.0  # pixels
            loss = torch.where(
                error < delta,
                0.5 * error ** 2,
                delta * (error - 0.5 * delta)
            ).mean()
            
            losses.append(loss)
            num_valid += 1
        
        if len(losses) == 0:
            return torch.tensor(0.0, device=device), 0
        
        return torch.stack(losses).mean(), num_valid


def feature_consistency_loss(feat1, feat2, H_pred, temperature=0.1):
    """
    Feature consistency loss: Warped features should match
    
    This encourages the network to learn features that are consistent
    under the predicted transformation.
    
    Input:
        feat1, feat2 - (B, C, H_f, W_f) feature maps
        H_pred - (B, 3, 3) predicted homography
        temperature - softmax temperature
    Output:
        loss - scalar
    """
    B, C, H_f, W_f = feat1.shape
    device = feat1.device
    
    # Create grid for warping
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, H_f, device=device),
        torch.linspace(-1, 1, W_f, device=device),
        indexing='ij'
    )
    grid = torch.stack([x, y, torch.ones_like(x)], dim=-1)
    grid = grid.view(1, -1, 3).expand(B, -1, -1)
    
    # Warp grid with H_pred
    H_inv = torch.inverse(H_pred)
    warped_grid = torch.bmm(grid, H_inv.transpose(1, 2))
    warped_grid = warped_grid[..., :2] / (warped_grid[..., 2:3] + 1e-8)
    warped_grid = warped_grid.view(B, H_f, W_f, 2)
    
    # Sample feat2 at warped locations
    feat2_warped = F.grid_sample(
        feat2, warped_grid, mode='bilinear',
        padding_mode='zeros', align_corners=True
    )
    
    # Create validity mask
    valid = (warped_grid.abs() <= 1).all(dim=-1)  # (B, H_f, W_f)
    
    # Normalize features
    feat1_norm = F.normalize(feat1, dim=1)  # (B, C, H_f, W_f)
    feat2_warped_norm = F.normalize(feat2_warped, dim=1)
    
    # Compute cosine similarity
    cos_sim = (feat1_norm * feat2_warped_norm).sum(dim=1)  # (B, H_f, W_f)
    
    # Loss: 1 - cos_sim for valid regions
    loss = (1 - cos_sim) * valid.float()
    loss = loss.sum() / (valid.float().sum() + 1e-8)
    
    return loss


def ssim_loss(img1, img2_warped, window_size=11):
    """
    Structural Similarity (SSIM) loss
    """
    C = img1.shape[1]
    
    # Create gaussian window
    sigma = 1.5
    gauss = torch.exp(-torch.arange(window_size).float() ** 2 / (2 * sigma ** 2))
    gauss = gauss / gauss.sum()
    window = gauss.unsqueeze(1) * gauss.unsqueeze(0)
    window = window.unsqueeze(0).unsqueeze(0).expand(C, 1, -1, -1)
    window = window.to(img1.device)
    
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=C)
    mu2 = F.conv2d(img2_warped, window, padding=window_size//2, groups=C)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size//2, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(img2_warped * img2_warped, window, padding=window_size//2, groups=C) - mu2_sq
    sigma12 = F.conv2d(img1 * img2_warped, window, padding=window_size//2, groups=C) - mu1_mu2
    
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    ssim = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
           ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return 1 - ssim.mean()


class HomographyLoss(nn.Module):
    """
    Combined loss for homography estimation training
    
    Loss = w_corner * corner_loss + w_param * param_loss + w_photo * photo_loss
           + w_flow * flow_loss + w_xfeat * xfeat_loss
    """
    
    def __init__(self,
                 corner_weight=1.0,
                 param_weight=0.1,
                 photo_weight=0.0,
                 flow_weight=0.5,
                 feat_weight=0.1,
                 img_size=(128, 128),
                 use_robust_corner=True,
                 robust_delta=5.0):
        super().__init__()
        
        self.corner_weight = corner_weight
        self.param_weight = param_weight
        self.photo_weight = photo_weight
        self.flow_weight = flow_weight
        self.feat_weight = feat_weight
        self.img_size = img_size
        self.use_robust_corner = use_robust_corner
        self.robust_delta = robust_delta
        
    def forward(self, H_pred, delta_h_pred, H_gt, delta_h_gt,
                img1=None, img2=None, feat1=None, feat2=None, mask=None):
        """
        Compute combined loss
        
        Returns:
            losses - dict containing individual and total losses
        """
        losses = {}
        total_loss = 0
        
        # Corner loss (main)
        if self.corner_weight > 0:
            if self.use_robust_corner:
                loss_corner = robust_corner_loss(H_pred, H_gt, self.img_size, self.robust_delta)
            else:
                loss_corner = corner_loss(H_pred, H_gt, self.img_size)
            losses['corner'] = loss_corner
            total_loss += self.corner_weight * loss_corner
        
        # Parameter loss (auxiliary)
        if self.param_weight > 0:
            loss_param = parameter_loss(delta_h_pred, delta_h_gt)
            losses['param'] = loss_param
            total_loss += self.param_weight * loss_param
        
        # Grid flow loss (more stable than corner loss alone)
        if self.flow_weight > 0:
            loss_flow = grid_flow_loss(H_pred, H_gt, self.img_size)
            losses['flow'] = loss_flow
            total_loss += self.flow_weight * loss_flow
        
        # Photometric loss (optional)
        if self.photo_weight > 0 and img1 is not None and img2 is not None:
            loss_photo = photometric_loss(img1, img2, H_pred, mask)
            losses['photo'] = loss_photo
            total_loss += self.photo_weight * loss_photo
        
        # Feature consistency loss (optional)
        if self.feat_weight > 0 and feat1 is not None and feat2 is not None:
            loss_feat = feature_consistency_loss(feat1, feat2, H_pred)
            losses['feat'] = loss_feat
            total_loss += self.feat_weight * loss_feat
        
        losses['total'] = total_loss
        return losses


class MultiScaleLoss(nn.Module):
    """
    Multi-scale loss for iterative refinement models
    Applies loss at each iteration with increasing weight
    """
    
    def __init__(self, base_loss, num_scales=2, scale_weights=None):
        super().__init__()
        
        self.base_loss = base_loss
        self.num_scales = num_scales
        
        if scale_weights is None:
            # Increasing weights: later iterations are more important
            scale_weights = [1.0 / (2 ** (num_scales - i - 1)) 
                           for i in range(num_scales)]
        self.scale_weights = scale_weights
        
    def forward(self, H_list, delta_h_list, H_gt, delta_h_gt, **kwargs):
        """
        Input:
            H_list - list of (B, 3, 3) homographies at each iteration
            delta_h_list - list of (B, 8) parameters at each iteration
        """
        losses = {'total': 0}
        
        for i, (H, delta_h) in enumerate(zip(H_list, delta_h_list)):
            scale_losses = self.base_loss(H, delta_h, H_gt, delta_h_gt, **kwargs)
            
            for key, val in scale_losses.items():
                losses[f'{key}_s{i}'] = val
                if key == 'total':
                    losses['total'] += self.scale_weights[i] * val
        
        return losses


if __name__ == '__main__':
    # Test losses
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    B = 4
    
    # Random homographies
    H_gt = torch.eye(3, device=device).unsqueeze(0).expand(B, -1, -1).clone()
    H_gt += torch.randn(B, 3, 3, device=device) * 0.1
    
    H_pred = H_gt + torch.randn(B, 3, 3, device=device) * 0.05
    
    delta_h_gt = torch.randn(B, 8, device=device) * 0.1
    delta_h_pred = delta_h_gt + torch.randn(B, 8, device=device) * 0.05
    
    print("Testing loss functions:")
    print(f"  Corner loss: {corner_loss(H_pred, H_gt):.4f}")
    print(f"  Robust corner loss: {robust_corner_loss(H_pred, H_gt):.4f}")
    print(f"  Grid flow loss: {grid_flow_loss(H_pred, H_gt):.4f}")
    print(f"  Parameter loss: {parameter_loss(delta_h_pred, delta_h_gt):.4f}")
    print(f"  MACE (per sample): {mace_loss(H_pred, H_gt)}")
    
    # Test combined loss
    loss_fn = HomographyLoss(
        corner_weight=1.0, 
        param_weight=0.1, 
        flow_weight=0.5,
        use_robust_corner=True
    )
    losses = loss_fn(H_pred, delta_h_pred, H_gt, delta_h_gt)
    print(f"\nCombined losses: {losses}")
