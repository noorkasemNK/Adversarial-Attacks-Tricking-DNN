#!/usr/bin/env python3
"""
Pattern Coloring Script - Recreating Figure 1 results
Based on: Probabilistic Color-by-Numbers: Suggesting Pattern Colorizations Using Factor Graphs
"""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pillow_heif
from scipy import ndimage
from sklearn.cluster import KMeans
import cv2

# Register HEIF opener
pillow_heif.register_heif_opener()

def load_image(image_path):
    """Load HEIC or other image formats"""
    try:
        img = Image.open(image_path)
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        return np.array(img)
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

def extract_pattern_regions(image):
    """
    Extract pattern regions from the image.
    This identifies distinct regions that should be colored.
    Uses multiple methods to handle both line-art and filled patterns.
    """
    # Convert to grayscale for region detection
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
    
    # Method 1: Try edge-based segmentation
    edges = cv2.Canny(gray, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    height, width = gray.shape
    region_mask = np.zeros((height, width), dtype=np.int32)
    
    # Fill regions from contours
    region_id = 1
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:  # Filter small regions
            cv2.fillPoly(region_mask, [contour], region_id)
            region_id += 1
    
    # Method 2: If edge detection didn't find many regions, try watershed/connected components
    if region_id < 3:
        # Use thresholding to find regions
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Find connected components
        num_labels, labels = cv2.connectedComponents(thresh)
        if num_labels > 2:  # More than background + 1 region
            region_mask = labels.astype(np.int32)
            # Remove background (label 0)
            region_mask[region_mask == 0] = -1
            region_mask[region_mask > 0] += region_id - 1
    
    # If still no good regions, use a simple grid-based approach
    if np.max(region_mask) < 2:
        # Create a simple grid of regions for demonstration
        grid_size = 4
        h_step = height // grid_size
        w_step = width // grid_size
        region_mask = np.zeros((height, width), dtype=np.int32)
        region_id = 1
        for i in range(grid_size):
            for j in range(grid_size):
                y1, y2 = i * h_step, min((i + 1) * h_step, height)
                x1, x2 = j * w_step, min((j + 1) * w_step, width)
                region_mask[y1:y2, x1:x2] = region_id
                region_id += 1
    
    return region_mask, gray

def simple_color_compatibility(colors):
    """
    Simple color compatibility function.
    Based on color harmony principles.
    """
    if len(colors) < 2:
        return 1.0
    
    # Convert RGB to LAB for better color distance
    colors_lab = []
    for color in colors:
        # Simple RGB to LAB approximation
        r, g, b = color[0]/255.0, color[1]/255.0, color[2]/255.0
        # Convert to XYZ
        r = r/12.92 if r <= 0.04045 else ((r+0.055)/1.055)**2.4
        g = g/12.92 if g <= 0.04045 else ((g+0.055)/1.055)**2.4
        b = b/12.92 if b <= 0.04045 else ((b+0.055)/1.055)**2.4
        
        x = r*0.4124 + g*0.3576 + b*0.1805
        y = r*0.2126 + g*0.7152 + b*0.0722
        z = r*0.0193 + g*0.1192 + b*0.9505
        
        # Convert to LAB
        x /= 0.95047
        z /= 1.08883
        
        fx = x**(1/3) if x > 0.008856 else (7.787*x + 16/116)
        fy = y**(1/3) if y > 0.008856 else (7.787*y + 16/116)
        fz = z**(1/3) if z > 0.008856 else (7.787*z + 16/116)
        
        L = 116*fy - 16
        a = 500*(fx - fy)
        b = 200*(fy - fz)
        colors_lab.append([L, a, b])
    
    # Calculate compatibility based on color distance
    compatibility = 0.0
    for i in range(len(colors_lab)):
        for j in range(i+1, len(colors_lab)):
            dist = np.sqrt(sum((colors_lab[i][k] - colors_lab[j][k])**2 for k in range(3)))
            # Prefer moderate distances (not too similar, not too different)
            compatibility += np.exp(-(dist - 50)**2 / 2000)
    
    return compatibility / (len(colors) * (len(colors) - 1) / 2)

def generate_color_palette(n_colors=5):
    """Generate a harmonious color palette"""
    # Use a simple approach: sample from a color space
    # This is a simplified version - the paper uses learned palettes
    hues = np.linspace(0, 360, n_colors)
    colors = []
    for hue in hues:
        # Convert HSV to RGB
        h = hue / 360.0
        s = 0.6 + np.random.random() * 0.3
        v = 0.5 + np.random.random() * 0.4
        from matplotlib.colors import hsv_to_rgb
        rgb = np.array(hsv_to_rgb([h, s, v])) * 255
        colors.append(rgb.astype(np.uint8))
    return colors

def colorize_pattern(region_mask, method='sampled', palette=None):
    """
    Colorize the pattern regions.
    method: 'sampled' (like the paper) or 'random'
    """
    unique_regions = np.unique(region_mask[region_mask > 0])
    n_regions = len(unique_regions)
    
    if palette is None:
        palette = generate_color_palette(min(n_regions, 8))
    
    n_colors = len(palette)
    colored = np.zeros((*region_mask.shape, 3), dtype=np.uint8)
    
    if method == 'random':
        # Random coloring (like right panel of Figure 1)
        region_colors = {}
        for region_id in unique_regions:
            region_colors[region_id] = palette[np.random.randint(n_colors)]
    else:
        # Sampled coloring (simplified version of the paper's MCMC approach)
        # This is a simplified greedy approach
        region_colors = {}
        used_colors = []
        
        for region_id in unique_regions:
            # Try each color and pick the one with best compatibility
            best_color = None
            best_score = -np.inf
            
            for color in palette:
                test_colors = used_colors + [color]
                score = simple_color_compatibility(test_colors)
                if score > best_score:
                    best_score = score
                    best_color = color
            
            region_colors[region_id] = best_color
            used_colors.append(best_color)
    
    # Apply colors to regions
    for region_id in unique_regions:
        mask = (region_mask == region_id)
        colored[mask] = region_colors[region_id]
    
    return colored

def create_figure1_style_results(image_path, output_path='figure1_results.png'):
    """
    Create Figure 1 style visualization:
    - Left: Input pattern (uncolored, showing lightness)
    - Middle: Sampled colorings
    - Right: Random colorings
    """
    # Load image
    print(f"Loading image: {image_path}")
    image = load_image(image_path)
    if image is None:
        return
    
    print("Extracting pattern regions...")
    region_mask, gray = extract_pattern_regions(image)
    
    # Create three panels
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Left panel: Input pattern (lightness visualization)
    axes[0].imshow(gray, cmap='gray')
    axes[0].set_title('Input Pattern', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Middle panel: Sampled colorings
    print("Generating sampled colorings...")
    sampled_colored = colorize_pattern(region_mask, method='sampled')
    axes[1].imshow(sampled_colored)
    axes[1].set_title('Sampled Colorings', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # Right panel: Random colorings
    print("Generating random colorings...")
    random_colored = colorize_pattern(region_mask, method='random')
    axes[2].imshow(random_colored)
    axes[2].set_title('Random Colorings', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Results saved to: {output_path}")
    plt.close()  # Close instead of show for non-interactive execution

if __name__ == "__main__":
    image_path = "IMG_4961.heic"
    create_figure1_style_results(image_path)

