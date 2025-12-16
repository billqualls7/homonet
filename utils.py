"""
Utility functions for image preprocessing

Unified preprocessing pipeline:
- RGB to grayscale conversion (standard weights)
- Normalization
- Resizing
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2


def rgb_to_grayscale(rgb_tensor):
    """
    Convert RGB tensor to grayscale using standard weights
    
    Args:
        rgb_tensor: (B, 3, H, W) or (3, H, W) or (H, W, 3) RGB tensor
    Returns:
        gray_tensor: (B, 1, H, W) or (1, H, W) grayscale tensor
    """
    if len(rgb_tensor.shape) == 4:
        # (B, 3, H, W)
        gray = rgb_tensor[:, 0:1] * 0.299 + rgb_tensor[:, 1:2] * 0.587 + rgb_tensor[:, 2:3] * 0.114
    elif len(rgb_tensor.shape) == 3:
        if rgb_tensor.shape[0] == 3:
            # (3, H, W)
            gray = rgb_tensor[0:1] * 0.299 + rgb_tensor[1:2] * 0.587 + rgb_tensor[2:3] * 0.114
        elif rgb_tensor.shape[2] == 3:
            # (H, W, 3) - convert to (3, H, W) first
            rgb_tensor = rgb_tensor.permute(2, 0, 1)
            gray = rgb_tensor[0:1] * 0.299 + rgb_tensor[1:2] * 0.587 + rgb_tensor[2:3] * 0.114
        else:
            # Already grayscale
            gray = rgb_tensor.unsqueeze(0) if len(rgb_tensor.shape) == 2 else rgb_tensor
    else:
        raise ValueError(f"Unsupported tensor shape: {rgb_tensor.shape}")
    
    return gray


def preprocess_image_for_network(img, target_size=(256, 256), normalize=True):
    """
    Unified preprocessing: convert to grayscale and prepare for network
    
    Args:
        img: Input image - can be:
            - PIL Image (RGB or L)
            - numpy array (H, W, 3) or (H, W) or (H, W, 1)
            - torch.Tensor (3, H, W) or (1, H, W) or (B, 3, H, W)
        target_size: (H, W) target size
        normalize: Whether to normalize to [0, 1]
        
    Returns:
        tensor: (1, 1, H, W) grayscale tensor ready for network input
    """
    # Convert to tensor if needed
    if isinstance(img, Image.Image):
        # PIL Image
        if img.mode == 'RGB':
            img_array = np.array(img)
            img_tensor = torch.from_numpy(img_array).float()
            img_tensor = img_tensor.permute(2, 0, 1)  # (3, H, W)
            # Convert to grayscale
            img_tensor = rgb_to_grayscale(img_tensor)  # (1, H, W)
        elif img.mode == 'L':
            img_array = np.array(img)
            img_tensor = torch.from_numpy(img_array).float()
            img_tensor = img_tensor.unsqueeze(0)  # (1, H, W)
        else:
            raise ValueError(f"Unsupported PIL image mode: {img.mode}")
            
    elif isinstance(img, np.ndarray):
        # numpy array
        if len(img.shape) == 3:
            if img.shape[2] == 3:
                # RGB: (H, W, 3)
                img_tensor = torch.from_numpy(img).float()
                img_tensor = img_tensor.permute(2, 0, 1)  # (3, H, W)
                img_tensor = rgb_to_grayscale(img_tensor)  # (1, H, W)
            elif img.shape[2] == 1:
                # Grayscale with channel: (H, W, 1)
                img_tensor = torch.from_numpy(img).float()
                img_tensor = img_tensor.permute(2, 0, 1)  # (1, H, W)
            else:
                raise ValueError(f"Unsupported array shape: {img.shape}")
        elif len(img.shape) == 2:
            # Grayscale: (H, W)
            img_tensor = torch.from_numpy(img).float()
            img_tensor = img_tensor.unsqueeze(0)  # (1, H, W)
        else:
            raise ValueError(f"Unsupported array shape: {img.shape}")
            
    elif isinstance(img, torch.Tensor):
        # Already a tensor
        if len(img.shape) == 4:
            # (B, C, H, W)
            if img.shape[1] == 3:
                img_tensor = rgb_to_grayscale(img)  # (B, 1, H, W)
            elif img.shape[1] == 1:
                img_tensor = img
            else:
                raise ValueError(f"Unsupported tensor shape: {img.shape}")
        elif len(img.shape) == 3:
            # (C, H, W) or (H, W, C)
            if img.shape[0] == 3:
                # (3, H, W)
                img_tensor = rgb_to_grayscale(img)  # (1, H, W)
            elif img.shape[0] == 1:
                # (1, H, W)
                img_tensor = img
            elif img.shape[2] == 3:
                # (H, W, 3)
                img_tensor = img.permute(2, 0, 1)  # (3, H, W)
                img_tensor = rgb_to_grayscale(img_tensor)  # (1, H, W)
            else:
                raise ValueError(f"Unsupported tensor shape: {img.shape}")
        elif len(img.shape) == 2:
            # (H, W)
            img_tensor = img.unsqueeze(0)  # (1, H, W)
        else:
            raise ValueError(f"Unsupported tensor shape: {img.shape}")
    else:
        raise TypeError(f"Unsupported input type: {type(img)}")
    
    # Ensure single batch dimension
    if len(img_tensor.shape) == 3:
        img_tensor = img_tensor.unsqueeze(0)  # (1, 1, H, W)
    
    # Resize if needed
    if img_tensor.shape[-2:] != target_size:
        img_tensor = F.interpolate(
            img_tensor, 
            size=target_size, 
            mode='bilinear', 
            align_corners=False
        )
    
    # Normalize to [0, 1]
    if normalize:
        if img_tensor.max() > 1.0:
            img_tensor = img_tensor / 255.0
    
    return img_tensor  # (1, 1, H, W)


def preprocess_batch(imgs, target_size=(256, 256), normalize=True):
    """
    Preprocess a batch of images
    
    Args:
        imgs: List of images or tensor (B, C, H, W)
        target_size: (H, W) target size
        normalize: Whether to normalize
        
    Returns:
        tensor: (B, 1, H, W) batch of grayscale images
    """
    if isinstance(imgs, torch.Tensor):
        # Already a batch tensor
        if imgs.shape[1] == 3:
            # RGB batch: convert to grayscale
            imgs = rgb_to_grayscale(imgs)  # (B, 1, H, W)
        elif imgs.shape[1] == 1:
            # Already grayscale
            pass
        else:
            raise ValueError(f"Unsupported batch shape: {imgs.shape}")
    else:
        # List of images
        processed = []
        for img in imgs:
            processed.append(preprocess_image_for_network(img, target_size, normalize))
        imgs = torch.cat(processed, dim=0)  # (B, 1, H, W)
    
    # Resize if needed
    if imgs.shape[-2:] != target_size:
        imgs = F.interpolate(imgs, size=target_size, mode='bilinear', align_corners=False)
    
    return imgs


if __name__ == '__main__':
    # Test preprocessing
    print("Testing image preprocessing...")
    
    # Test PIL Image
    test_img_rgb = Image.new('RGB', (100, 100), color='red')
    gray_tensor = preprocess_image_for_network(test_img_rgb, (256, 256))
    print(f"  PIL RGB -> Tensor: {gray_tensor.shape}")
    
    # Test numpy array
    test_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    gray_tensor = preprocess_image_for_network(test_array, (256, 256))
    print(f"  Numpy RGB -> Tensor: {gray_tensor.shape}")
    
    # Test torch tensor
    test_tensor = torch.randn(3, 100, 100) * 255
    gray_tensor = preprocess_image_for_network(test_tensor, (256, 256))
    print(f"  Tensor RGB -> Tensor: {gray_tensor.shape}")
    
    # Test batch
    batch = torch.randn(4, 3, 100, 100) * 255
    gray_batch = preprocess_batch(batch, (256, 256))
    print(f"  Batch RGB -> Tensor: {gray_batch.shape}")
    
    print("All tests passed!")

