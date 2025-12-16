"""
Dataset for Homography Estimation Training

Generates synthetic homography pairs from single images:
1. Load image and resize to target size (no extra border for cropping)
2. Generate random homography H in normalized coordinates [-1, 1]
3. Warp image with H to create pair
4. Return (img1, img2, H, delta_h)

Key fix: H is generated directly in normalized coordinates for the target size,
so no coordinate conversion issues after crop/resize.

Supports:
- Random geometric augmentations (homography)
- Random photometric augmentations
- Multi-scale difficulty curriculum
"""

import os
import glob
import random
import math
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torchvision import transforms

import cv2


def generate_normalized_homography(difficulty=0.3):
    """
    Generate random homography matrix directly in normalized coordinates [-1, 1]
    
    This avoids coordinate conversion issues - the H works directly with
    normalized coordinates used by grid_sample.
    
    Args:
        difficulty: 0.0-1.0, controls transformation magnitude
        
    Returns:
        H: 3x3 homography matrix in normalized coordinates
        delta_h: 8 parameters (H - I flattened)
    """
    # Random rotation [-30, 30] degrees * difficulty
    theta = np.radians(np.random.uniform(-30, 30) * difficulty)
    c, s = np.cos(theta), np.sin(theta)
    
    # Random scale (in normalized space, scale affects the same way)
    scale_x = 1.0 + np.random.uniform(-0.3, 0.3) * difficulty
    scale_y = 1.0 + np.random.uniform(-0.3, 0.3) * difficulty
    
    # Random translation in normalized coords [-1, 1] -> small fraction
    tx = np.random.uniform(-0.3, 0.3) * difficulty
    ty = np.random.uniform(-0.3, 0.3) * difficulty
    
    # Random shear
    shear_x = np.random.uniform(-0.2, 0.2) * difficulty
    shear_y = np.random.uniform(-0.2, 0.2) * difficulty
    
    # Random perspective (small values in normalized space)
    p1 = np.random.uniform(-0.0005, 0.0005) * difficulty
    p2 = np.random.uniform(-0.0005, 0.0005) * difficulty
    
    # Build transformation matrices (no center offset needed in normalized coords)
    # Rotation
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    
    # Scale
    S = np.array([[scale_x, 0, 0], [0, scale_y, 0], [0, 0, 1]], dtype=np.float32)
    
    # Translation
    T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float32)
    
    # Shear
    Sh = np.array([[1, shear_x, 0], [shear_y, 1, 0], [0, 0, 1]], dtype=np.float32)
    
    # Perspective
    P = np.array([[1, 0, 0], [0, 1, 0], [p1, p2, 1]], dtype=np.float32)
    
    # Compose: H = T @ S @ Sh @ R @ P
    H = T @ S @ Sh @ R @ P
    
    # Normalize so H[2,2] = 1
    H = H / H[2, 2]
    
    # Extract delta_h (difference from identity)
    I = np.eye(3, dtype=np.float32)
    delta = H - I
    delta_h = np.array([
        delta[0, 0], delta[0, 1], delta[0, 2],
        delta[1, 0], delta[1, 1], delta[1, 2],
        delta[2, 0], delta[2, 1]
    ], dtype=np.float32)
    
    return H, delta_h


def generate_4point_normalized_homography(perturbation_ratio=0.15):
    """
    Generate homography by perturbing 4 corners in normalized coordinates [-1, 1]
    
    This is more realistic as it directly controls corner displacement.
    
    Args:
        perturbation_ratio: max corner displacement as ratio of [-1,1] range
        
    Returns:
        H: 3x3 homography in normalized coordinates
        delta_h: 8 parameters
    """
    # Original corners in normalized coordinates
    corners_src = np.array([
        [-1, -1],  # top-left
        [1, -1],   # top-right
        [1, 1],    # bottom-right
        [-1, 1]    # bottom-left
    ], dtype=np.float32)
    
    # Perturbed corners
    perturbations = np.random.uniform(-perturbation_ratio, perturbation_ratio, (4, 2))
    corners_dst = corners_src + perturbations.astype(np.float32)
    
    # Compute homography
    H, _ = cv2.findHomography(corners_src, corners_dst)
    
    if H is None:
        H = np.eye(3, dtype=np.float32)
    
    H = H.astype(np.float32)
    H = H / H[2, 2]
    
    # Extract delta_h
    I = np.eye(3, dtype=np.float32)
    delta = H - I
    delta_h = np.array([
        delta[0, 0], delta[0, 1], delta[0, 2],
        delta[1, 0], delta[1, 1], delta[1, 2],
        delta[2, 0], delta[2, 1]
    ], dtype=np.float32)
    
    return H, delta_h


def generate_curriculum_homography(epoch, max_epochs, base_difficulty=0.1, max_difficulty=0.4):
    """
    Curriculum learning: gradually increase difficulty during training
    
    Args:
        epoch: current epoch
        max_epochs: total epochs
        base_difficulty: starting difficulty
        max_difficulty: ending difficulty
    
    Returns:
        H, delta_h
    """
    # Linear curriculum
    progress = min(1.0, epoch / (max_epochs * 0.7))  # Reach max at 70% of training
    difficulty = base_difficulty + (max_difficulty - base_difficulty) * progress
    
    return generate_normalized_homography(difficulty)


class PhotometricAugmentation:
    """
    Random photometric augmentations for grayscale images
    
    Stronger augmentations for better generalization:
    - Brightness/Contrast
    - Gaussian blur
    - Gaussian noise
    - Motion blur (optional)
    """
    
    def __init__(self, 
                 brightness=0.3,
                 contrast=0.3,
                 blur_prob=0.4,
                 noise_prob=0.4,
                 motion_blur_prob=0.1):
        
        self.brightness = brightness
        self.contrast = contrast
        self.blur_prob = blur_prob
        self.noise_prob = noise_prob
        self.motion_blur_prob = motion_blur_prob
        
    def __call__(self, img):
        """
        Args:
            img: torch.Tensor (1, H, W) grayscale image
        Returns:
            torch.Tensor (1, H, W)
        """
        # Brightness adjustment
        if random.random() < 0.5:
            factor = 1.0 + random.uniform(-self.brightness, self.brightness)
            img = img * factor
        
        # Contrast adjustment
        if random.random() < 0.5:
            factor = 1.0 + random.uniform(-self.contrast, self.contrast)
            mean = img.mean()
            img = (img - mean) * factor + mean
        
        # Random Gaussian blur
        if random.random() < self.blur_prob:
            kernel_size = random.choice([3, 5, 7])
            sigma = random.uniform(0.5, 2.5)
            img_pil = transforms.ToPILImage()(img)
            img_pil = transforms.GaussianBlur(kernel_size, sigma)(img_pil)
            img = transforms.ToTensor()(img_pil)
        
        # Random noise
        if random.random() < self.noise_prob:
            noise_level = random.uniform(0.01, 0.08)
            noise = torch.randn_like(img) * noise_level
            img = img + noise
        
        # Motion blur (simulates camera shake)
        if random.random() < self.motion_blur_prob:
            kernel_size = random.choice([5, 7, 9])
            # Create motion blur kernel
            kernel = np.zeros((kernel_size, kernel_size))
            if random.random() < 0.5:
                kernel[kernel_size//2, :] = 1.0 / kernel_size  # horizontal
            else:
                kernel[:, kernel_size//2] = 1.0 / kernel_size  # vertical
            kernel = torch.from_numpy(kernel).float().unsqueeze(0).unsqueeze(0)
            img = F.conv2d(img.unsqueeze(0), kernel, padding=kernel_size//2).squeeze(0)
        
        return torch.clamp(img, 0, 1)


class HomographyDataset(Dataset):
    """
    Dataset for homography estimation training
    
    Key improvement: H is generated directly in normalized coordinates,
    so there's no coordinate mismatch after resize operations.
    
    Features:
    - Single image -> warped pair generation
    - Multiple homography generation strategies
    - Strong photometric augmentation
    - Support for curriculum learning
    """
    
    def __init__(self,
                 img_dir,
                 img_size=(256, 256),
                 difficulty=0.3,
                 perturbation_ratio=0.15,
                 homography_type='4point',  # 'random', '4point', or 'mixed'
                 photometric_aug=True,
                 max_images=None,
                 epoch=0,
                 max_epochs=100,
                 use_curriculum=False):
        """
        Args:
            img_dir: Directory containing training images
            img_size: Output image size (H, W)
            difficulty: Transformation difficulty (0-1) for 'random' type
            perturbation_ratio: Corner perturbation ratio for '4point' type
            homography_type: 'random', '4point', or 'mixed'
            photometric_aug: Apply photometric augmentations
            max_images: Maximum number of images to use
            epoch: Current training epoch (for curriculum)
            max_epochs: Total training epochs (for curriculum)
            use_curriculum: Enable curriculum learning
        """
        super().__init__()
        
        self.img_size = img_size
        self.difficulty = difficulty
        self.perturbation_ratio = perturbation_ratio
        self.homography_type = homography_type
        self.epoch = epoch
        self.max_epochs = max_epochs
        self.use_curriculum = use_curriculum
        
        # Find all images
        self.img_paths = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG']:
            self.img_paths.extend(glob.glob(os.path.join(img_dir, '**', ext), recursive=True))
        
        if max_images is not None:
            random.shuffle(self.img_paths)
            self.img_paths = self.img_paths[:max_images]
        
        if len(self.img_paths) == 0:
            raise ValueError(f"No images found in {img_dir}")
        
        print(f"Found {len(self.img_paths)} images for training")
        
        # Augmentations
        self.photometric_aug = PhotometricAugmentation() if photometric_aug else None
        self.to_tensor = transforms.ToTensor()
        
    def set_epoch(self, epoch):
        """Update epoch for curriculum learning"""
        self.epoch = epoch
        
    def __len__(self):
        return len(self.img_paths)
    
    def _load_and_preprocess(self, path):
        """Load and preprocess image to target size directly"""
        img = Image.open(path).convert('L')  # Grayscale
        # Resize directly to target size - no extra border needed
        img = img.resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)
        return img
    
    def _generate_homography(self):
        """Generate homography based on configuration"""
        if self.use_curriculum:
            return generate_curriculum_homography(
                self.epoch, self.max_epochs,
                base_difficulty=0.1,
                max_difficulty=self.difficulty
            )
        
        if self.homography_type == '4point':
            return generate_4point_normalized_homography(self.perturbation_ratio)
        elif self.homography_type == 'random':
            return generate_normalized_homography(self.difficulty)
        elif self.homography_type == 'mixed':
            # 50/50 mix of both methods
            if random.random() < 0.5:
                return generate_4point_normalized_homography(self.perturbation_ratio)
            else:
                return generate_normalized_homography(self.difficulty)
        else:
            raise ValueError(f"Unknown homography type: {self.homography_type}")
    
    def _warp_image(self, img_tensor, H):
        """
        Warp image using homography in normalized coordinates
        
        H transforms source coordinates to target coordinates.
        To sample from source using target grid, we need H_inv.
        """
        C, H_img, W_img = img_tensor.shape
        device = img_tensor.device
        
        # Create normalized grid for target image
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, H_img, device=device),
            torch.linspace(-1, 1, W_img, device=device),
            indexing='ij'
        )
        grid = torch.stack([x, y, torch.ones_like(x)], dim=-1)
        grid = grid.view(-1, 3)  # (H*W, 3)
        
        # Apply inverse homography to find source coordinates
        H_inv = torch.inverse(H)
        warped_grid = grid @ H_inv.T
        warped_grid = warped_grid[:, :2] / (warped_grid[:, 2:3] + 1e-8)
        warped_grid = warped_grid.view(1, H_img, W_img, 2)
        
        # Sample from source image
        img_warped = F.grid_sample(
            img_tensor.unsqueeze(0), warped_grid,
            mode='bilinear', padding_mode='zeros', align_corners=True
        )
        
        return img_warped.squeeze(0)
    
    def __getitem__(self, idx):
        """
        Returns:
            img1: (1, H, W) source grayscale image
            img2: (1, H, W) warped image
            H: (3, 3) homography matrix in normalized coords
            delta_h: (8,) homography parameters
        """
        # Load image (already at target size)
        img = self._load_and_preprocess(self.img_paths[idx])
        img1 = self.to_tensor(img)  # (1, H, W)
        
        # Generate homography directly in normalized coordinates
        H_np, delta_h_np = self._generate_homography()
        
        H = torch.from_numpy(H_np)
        delta_h = torch.from_numpy(delta_h_np)
        
        # Warp image
        img2 = self._warp_image(img1, H)
        
        # Photometric augmentation on warped image only (asymmetric)
        if self.photometric_aug is not None:
            img2 = self.photometric_aug(img2)
        
        return {
            'img1': img1,       # (1, H, W)
            'img2': img2,       # (1, H, W)
            'H': H,             # (3, 3)
            'delta_h': delta_h  # (8,)
        }


class SyntheticPairDataset(Dataset):
    """
    On-the-fly synthetic pair generation
    
    Generates random textured images - useful for pretraining
    or when no real images are available.
    """
    
    def __init__(self, 
                 num_samples=10000,
                 img_size=(256, 256),
                 difficulty=0.3,
                 use_4point=True):
        
        self.num_samples = num_samples
        self.img_size = img_size
        self.difficulty = difficulty
        self.use_4point = use_4point
        
    def __len__(self):
        return self.num_samples
    
    def _generate_random_image(self):
        """Generate random textured grayscale image"""
        h, w = self.img_size
        
        # Random gradient background
        x = torch.linspace(0, 1, w).view(1, -1).expand(h, -1)
        y = torch.linspace(0, 1, h).view(-1, 1).expand(-1, w)
        
        # Random grayscale values
        c1 = torch.rand(1, 1, 1)
        c2 = torch.rand(1, 1, 1)
        
        # Random angle for gradient
        angle = random.random() * 2 * math.pi
        gradient = math.cos(angle) * x + math.sin(angle) * y
        img = c1 * gradient + c2 * (1 - gradient)
        
        # Add noise
        noise = torch.rand(1, h, w) * 0.3
        img = img + noise
        
        # Add random shapes (circles, rectangles)
        for _ in range(random.randint(5, 20)):
            cx, cy = random.randint(0, w-1), random.randint(0, h-1)
            r = random.randint(5, 30)
            color = torch.rand(1)
            
            yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
            mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2
            img[:, mask] = color.view(1, 1)
        
        # Add edges/lines
        for _ in range(random.randint(0, 5)):
            x1, y1 = random.randint(0, w-1), random.randint(0, h-1)
            x2, y2 = random.randint(0, w-1), random.randint(0, h-1)
            thickness = random.randint(1, 3)
            color = random.random()
            
            # Simple line drawing
            img_np = (img.squeeze().numpy() * 255).astype(np.uint8)
            cv2.line(img_np, (x1, y1), (x2, y2), int(color * 255), thickness)
            img = torch.from_numpy(img_np / 255.0).float().unsqueeze(0)
        
        return torch.clamp(img, 0, 1)  # (1, H, W)
    
    def __getitem__(self, idx):
        img1 = self._generate_random_image()
        
        # Generate homography in normalized coordinates
        if self.use_4point:
            H_np, delta_h_np = generate_4point_normalized_homography(self.difficulty)
        else:
            H_np, delta_h_np = generate_normalized_homography(self.difficulty)
        
        H = torch.from_numpy(H_np)
        delta_h = torch.from_numpy(delta_h_np)
        
        # Warp
        h, w = self.img_size
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, h),
            torch.linspace(-1, 1, w),
            indexing='ij'
        )
        grid = torch.stack([x, y, torch.ones_like(x)], dim=-1).view(-1, 3)
        
        H_inv = torch.inverse(H)
        warped_grid = grid @ H_inv.T
        warped_grid = warped_grid[:, :2] / (warped_grid[:, 2:3] + 1e-8)
        warped_grid = warped_grid.view(1, h, w, 2)
        
        img2 = F.grid_sample(img1.unsqueeze(0), warped_grid, 
                             mode='bilinear', padding_mode='reflection',
                             align_corners=True).squeeze(0)
        
        return {
            'img1': img1,
            'img2': img2,
            'H': H,
            'delta_h': delta_h
        }


class MixedDataset(Dataset):
    """
    Mixed dataset combining real images and synthetic data
    
    Similar to XFeat's training strategy which uses both
    MegaDepth (real) and synthetic warps.
    """
    
    def __init__(self, 
                 real_dataset, 
                 synthetic_dataset,
                 real_ratio=0.6):
        """
        Args:
            real_dataset: Dataset of real images
            synthetic_dataset: Dataset of synthetic images
            real_ratio: Ratio of real images in each batch
        """
        self.real_dataset = real_dataset
        self.synthetic_dataset = synthetic_dataset
        self.real_ratio = real_ratio
        
    def __len__(self):
        return max(len(self.real_dataset), len(self.synthetic_dataset))
    
    def __getitem__(self, idx):
        if random.random() < self.real_ratio:
            return self.real_dataset[idx % len(self.real_dataset)]
        else:
            return self.synthetic_dataset[idx % len(self.synthetic_dataset)]


def create_dataloader(img_dir=None,
                      batch_size=16,
                      img_size=(256, 256),
                      difficulty=0.3,
                      num_workers=4,
                      synthetic=False,
                      homography_type='4point',
                      use_curriculum=False,
                      epoch=0,
                      max_epochs=100,
                      **kwargs):
    """
    Create dataloader for training
    
    Args:
        img_dir: Path to image directory
        batch_size: Batch size
        img_size: Image size (H, W)
        difficulty: Homography difficulty
        num_workers: Number of data loading workers
        synthetic: Use synthetic data only
        homography_type: 'random', '4point', or 'mixed'
        use_curriculum: Enable curriculum learning
        epoch: Current epoch
        max_epochs: Total epochs
    """
    if synthetic or img_dir is None:
        dataset = SyntheticPairDataset(
            num_samples=10000,
            img_size=img_size,
            difficulty=difficulty,
            use_4point=(homography_type == '4point')
        )
    else:
        dataset = HomographyDataset(
            img_dir=img_dir,
            img_size=img_size,
            difficulty=difficulty,
            homography_type=homography_type,
            use_curriculum=use_curriculum,
            epoch=epoch,
            max_epochs=max_epochs,
            **kwargs
        )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if num_workers > 0 else False
    )
    
    return dataloader


if __name__ == '__main__':
    # Test synthetic dataset
    print("Testing SyntheticPairDataset...")
    dataset = SyntheticPairDataset(num_samples=100, img_size=(128, 128))
    sample = dataset[0]
    print(f"  img1 shape: {sample['img1'].shape}")
    print(f"  img2 shape: {sample['img2'].shape}")
    print(f"  H shape: {sample['H'].shape}")
    print(f"  delta_h shape: {sample['delta_h'].shape}")
    print(f"  H:\n{sample['H']}")
    
    # Verify H correctness: transform corners
    H = sample['H']
    corners = torch.tensor([
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
    ], dtype=torch.float32)
    
    transformed = corners @ H.T
    transformed = transformed[:, :2] / transformed[:, 2:3]
    print(f"  Transformed corners:\n{transformed}")
    
    # Test dataloader
    print("\nTesting dataloader...")
    loader = create_dataloader(synthetic=True, batch_size=8, img_size=(128, 128))
    batch = next(iter(loader))
    print(f"  Batch img1 shape: {batch['img1'].shape}")
    print(f"  Batch H shape: {batch['H'].shape}")
    
    # Test curriculum
    print("\nTesting curriculum learning...")
    for epoch in [0, 25, 50, 75, 100]:
        H, delta_h = generate_curriculum_homography(epoch, 100)
        delta_norm = np.linalg.norm(delta_h)
        print(f"  Epoch {epoch}: delta_h norm = {delta_norm:.4f}")
