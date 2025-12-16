"""
Inference and Demo Script for Homography Estimation

Features:
- Single image pair inference
- Real-time webcam demo
- Batch processing
- Visualization utilities
"""

import os
import argparse
import time
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import cv2

from model import HomographyNet
from utils import preprocess_image_for_network, preprocess_batch


def normalized_to_pixel_homography(H_norm, img_size):
    """
    Convert homography matrix from normalized coordinates [-1, 1] to pixel coordinates
    
    Args:
        H_norm: (3, 3) homography matrix in normalized coordinates
        img_size: (H, W) target image dimensions
    
    Returns:
        H_pixel: (3, 3) homography matrix in pixel coordinates
    """
    h, w = img_size
    
    # Transformation from normalized to pixel coordinates
    T_norm_to_pixel = np.array([
        [w/2.0, 0, w/2.0],
        [0, h/2.0, h/2.0],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # Transformation from pixel to normalized coordinates
    T_pixel_to_norm = np.array([
        [2.0/w, 0, -1],
        [0, 2.0/h, -1],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # Convert: H_pixel = T_norm_to_pixel @ H_norm @ T_pixel_to_norm
    H_pixel = T_norm_to_pixel @ H_norm @ T_pixel_to_norm
    H_pixel = H_pixel / H_pixel[2, 2]
    
    return H_pixel.astype(np.float32)


def load_model(checkpoint_path, device='cuda'):
    """
    Load trained model from checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    """
    # Create model
    model = HomographyNet(
        backbone='xfeat',  # Only 'xfeat' is supported
        head_type='attention'
    )
    
    # Load weights
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f'Loading checkpoint from {checkpoint_path}')
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print('Warning: No checkpoint provided, using random weights')
    
    model = model.to(device)
    model.eval()
    
    return model


def preprocess_image(img, target_size=(256, 256)):
    """
    Preprocess image for inference - always converts to grayscale
    
    Args:
        img: numpy array (H, W, C) BGR or PIL Image
        target_size: (H, W) target size
        
    Returns:
        tensor: (1, 1, H, W) grayscale tensor ready for network
    """
    # Use unified preprocessing (always grayscale)
    return preprocess_image_for_network(img, target_size, normalize=True)


def estimate_homography(model, img1, img2, device='cuda', target_size=(256, 256), convert_to_pixel=True):
    """
    Estimate homography between two images
    
    Args:
        model: Trained HomographyNet
        img1: Source image (numpy array or PIL Image) - automatically converted to grayscale
        img2: Target image - automatically converted to grayscale
        device: Device
        target_size: (H, W) size used for network input
        convert_to_pixel: If True, convert H from normalized to pixel coordinates
        
    Returns:
        H: 3x3 homography matrix (numpy) - in pixel coordinates if convert_to_pixel=True
        delta_h: 8 parameters (numpy)
    """
    # Get original image sizes
    if isinstance(img1, Image.Image):
        orig_size1 = img1.size[::-1]  # (H, W)
    else:
        orig_size1 = (img1.shape[0], img1.shape[1])
    
    if isinstance(img2, Image.Image):
        orig_size2 = img2.size[::-1]  # (H, W)
    else:
        orig_size2 = (img2.shape[0], img2.shape[1])
    
    # Preprocess (always grayscale)
    img1_tensor = preprocess_image(img1, target_size).to(device)
    img2_tensor = preprocess_image(img2, target_size).to(device)
    
    # Inference - model predicts H in normalized coordinates for target_size
    with torch.no_grad():
        H_norm, delta_h = model(img1_tensor, img2_tensor)
    
    H_norm = H_norm[0].cpu().numpy()
    delta_h = delta_h[0].cpu().numpy()
    
    # Convert from normalized coordinates to pixel coordinates
    if convert_to_pixel:
        # H_norm maps from img1 (normalized, target_size) to img2 (normalized, target_size)
        # We need H_pixel that maps from img1 (pixel, orig_size1) to img2 (pixel, orig_size2)
        
        # Step 1: Convert H_norm to pixel coordinates for target_size
        # This gives us H_target: img1 (pixel, target_size) -> img2 (pixel, target_size)
        H_target = normalized_to_pixel_homography(H_norm, target_size)
        
        # Step 2: Scale to original image sizes
        # We need to account for scaling from target_size to original sizes
        # H maps from img1 to img2, so we need to scale based on both
        
        # Transformation matrices for scaling
        # Scale from target_size to orig_size1 (source)
        T1_scale = np.array([
            [orig_size1[1] / target_size[1], 0, 0],
            [0, orig_size1[0] / target_size[0], 0],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # Scale from target_size to orig_size2 (target)
        T2_scale = np.array([
            [orig_size2[1] / target_size[1], 0, 0],
            [0, orig_size2[0] / target_size[0], 0],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # Scale the homography: H_pixel = T2_scale @ H_target @ T1_scale^-1
        T1_scale_inv = np.linalg.inv(T1_scale)
        H = T2_scale @ H_target @ T1_scale_inv
        H = H / H[2, 2]
    else:
        H = H_norm
    
    return H, delta_h


def warp_image(img, H, output_size=None):
    """
    Warp image using homography
    
    Args:
        img: Input image (numpy array)
        H: 3x3 homography matrix
        output_size: (H, W) output size, default same as input
        
    Returns:
        warped: Warped image
    """
    if output_size is None:
        output_size = (img.shape[0], img.shape[1])
    
    H_inv = np.linalg.inv(H)
    warped = cv2.warpPerspective(img, H_inv, (output_size[1], output_size[0]))
    
    return warped


def visualize_homography(img1, img2, H, save_path=None):
    """
    Visualize homography estimation result
    
    Args:
        img1: Source image
        img2: Target image
        H: Estimated homography
        save_path: Optional path to save visualization
    """
    import matplotlib.pyplot as plt
    
    # Ensure images are numpy arrays
    if isinstance(img1, Image.Image):
        img1 = np.array(img1)
    if isinstance(img2, Image.Image):
        img2 = np.array(img2)
    
    # Warp img2 to img1
    img2_warped = warp_image(img2, H, (img1.shape[0], img1.shape[1]))
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].imshow(img1)
    axes[0, 0].set_title('Source Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(img2)
    axes[0, 1].set_title('Target Image')
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(img2_warped)
    axes[1, 0].set_title('Target Warped to Source')
    axes[1, 0].axis('off')
    
    # Overlay
    if len(img1.shape) == 3:
        overlay = img1.astype(float) * 0.5 + img2_warped.astype(float) * 0.5
        overlay = overlay.astype(np.uint8)
    else:
        # Grayscale: blend two grayscale images
        overlay = img1.astype(float) * 0.5 + img2_warped.astype(float) * 0.5
        overlay = overlay.astype(np.uint8)
    axes[1, 1].imshow(overlay, cmap='gray' if len(overlay.shape) == 2 else None)
    axes[1, 1].set_title('Overlay (Source + Warped Target)')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved visualization to {save_path}')
    
    plt.show()
    
    return fig


def draw_matches_with_homography(img1, img2, H, num_points=50):
    """
    Draw grid points and their transformations
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    # Create grid points on img1
    grid_h, grid_w = 7, 7
    pts1 = []
    for i in range(grid_h):
        for j in range(grid_w):
            x = int(w1 * (j + 0.5) / grid_w)
            y = int(h1 * (i + 0.5) / grid_h)
            pts1.append([x, y])
    pts1 = np.array(pts1, dtype=np.float32).reshape(-1, 1, 2)
    
    # Transform points
    pts2 = cv2.perspectiveTransform(pts1, H)
    
    # Ensure images are 3-channel for color drawing
    if len(img1.shape) == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if len(img2.shape) == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    
    # Create output image
    out_img = np.hstack([img1, img2])
    
    # Draw matches
    for i, (p1, p2) in enumerate(zip(pts1, pts2)):
        p1 = tuple(map(int, p1[0]))
        p2 = tuple(map(int, p2[0] + np.array([w1, 0])))
        
        color = tuple(map(int, np.random.randint(0, 255, 3).tolist()))
        cv2.circle(out_img, p1, 5, color, -1)
        cv2.circle(out_img, p2, 5, color, -1)
        cv2.line(out_img, p1, p2, color, 1)
    
    return out_img


class RealtimeDemo:
    """
    Real-time homography estimation demo using webcam
    Always uses grayscale for maximum speed
    """
    
    def __init__(self, model, device='cuda', target_size=(256, 256)):
        self.model = model
        self.device = device
        self.target_size = target_size
        
        self.ref_frame = None
        self.ref_tensor = None
        
    def set_reference(self, frame):
        """Set reference frame - automatically converts to grayscale"""
        self.ref_frame = frame.copy()
        self.ref_tensor = preprocess_image(frame, self.target_size).to(self.device)
        
    def process_frame(self, frame):
        """Process single frame"""
        if self.ref_frame is None:
            return frame, None
        
        # Preprocess (always grayscale)
        frame_tensor = preprocess_image(frame, self.target_size).to(self.device)
        
        # Estimate homography
        t0 = time.time()
        with torch.no_grad():
            H, delta_h = self.model(self.ref_tensor, frame_tensor)
        inference_time = time.time() - t0
        
        H = H[0].cpu().numpy()
        
        # Draw visualization
        vis_frame = self.visualize(frame, H, inference_time)
        
        return vis_frame, H
    
    def visualize(self, frame, H, inference_time):
        """Create visualization"""
        h, w = frame.shape[:2]
        
        # Define corners
        corners = np.array([
            [0, 0], [w-1, 0], [w-1, h-1], [0, h-1]
        ], dtype=np.float32).reshape(-1, 1, 2)
        
        # Transform corners
        corners_transformed = cv2.perspectiveTransform(corners, H)
        
        # Ensure frames are 3-channel for color drawing
        vis = frame.copy()
        if len(vis.shape) == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
        
        ref_vis = self.ref_frame.copy()
        if len(ref_vis.shape) == 2:
            ref_vis = cv2.cvtColor(ref_vis, cv2.COLOR_GRAY2BGR)
        
        # Draw transformed quadrilateral
        pts = corners_transformed.reshape(-1, 2).astype(int)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
        
        # Draw original corners on reference
        cv2.polylines(ref_vis, [corners.reshape(-1, 2).astype(int)], True, (0, 255, 0), 2)
        
        # Concatenate
        output = np.hstack([ref_vis, vis])
        
        # Add text
        fps = 1.0 / inference_time if inference_time > 0 else 0
        cv2.putText(output, f'FPS: {fps:.1f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(output, 'Press "s" to set reference', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(output, 'Press "q" to quit', (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return output
    
    def run(self, camera_id=0):
        """Run real-time demo"""
        cap = cv2.VideoCapture(camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print('Starting real-time demo...')
        print('Press "s" to set reference frame')
        print('Press "q" to quit')
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            if self.ref_frame is not None:
                vis_frame, H = self.process_frame(frame)
            else:
                vis_frame = frame.copy()
                cv2.putText(vis_frame, 'Press "s" to set reference', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Homography Estimation Demo', vis_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.set_reference(frame)
                print('Reference frame set!')
        
        cap.release()
        cv2.destroyAllWindows()


def benchmark(model, device='cuda', num_runs=100, img_size=(256, 256)):
    """
    Benchmark inference speed
    """
    model.eval()
    
    # Create dummy grayscale input (1 channel)
    img1 = torch.randn(1, 1, *img_size).to(device)
    img2 = torch.randn(1, 1, *img_size).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(img1, img2)
    
    # Synchronize if using CUDA
    if device == 'cuda':
        torch.cuda.synchronize()
    
    # Benchmark
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(img1, img2)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    elapsed = time.time() - start_time
    avg_time = elapsed / num_runs * 1000  # ms
    fps = num_runs / elapsed
    
    print(f'Benchmark results ({device}):')
    print(f'  Image size: {img_size}')
    print(f'  Average inference time: {avg_time:.2f} ms')
    print(f'  FPS: {fps:.1f}')
    
    return avg_time, fps


def main():
    parser = argparse.ArgumentParser(description='Homography Estimation Inference')
    
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--mode', type=str, default='pair',
                        choices=['demo', 'pair', 'benchmark'],
                        help='Inference mode')
    parser.add_argument('--img1', type=str, default=None,
                        help='Path to first image (for pair mode)')
    parser.add_argument('--img2', type=str, default=None,
                        help='Path to second image (for pair mode)')
    parser.add_argument('--output', type=str, default='output.png',
                        help='Output path for visualization')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera ID for demo mode')
    args = parser.parse_args()
    
    # Check device
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')
    
    # Load model
    model = load_model(args.checkpoint, device)
    
    if args.mode == 'benchmark':
        # Benchmark
        benchmark(model, device)
        if device == 'cuda':
            benchmark(model.cpu(), 'cpu')
    
    elif args.mode == 'pair':
        # Single pair inference
        if args.img1 is None or args.img2 is None:
            print('Error: --img1 and --img2 required for pair mode')
            return
        
        img1 = np.array(Image.open(args.img1).convert('RGB'))
        img2 = np.array(Image.open(args.img2).convert('RGB'))
        
        print('Estimating homography...')
        H, delta_h = estimate_homography(model, img1, img2, device)
        
        print(f'Estimated homography:\n{H}')
        print(f'Parameters: {delta_h}')
        
        visualize_homography(img1, img2, H, args.output)
    
    elif args.mode == 'demo':
        # Real-time demo
        demo = RealtimeDemo(model, device)
        demo.run(args.camera)


if __name__ == '__main__':
    main()

