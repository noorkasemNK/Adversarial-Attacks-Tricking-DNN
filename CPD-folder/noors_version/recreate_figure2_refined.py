#!/usr/bin/env python3
"""
Refined recreation of Figure 2 with color-aware pattern coloring
Matches academic paper figure style more closely
"""
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import numpy as np
from pathlib import Path

def load_image(image_path):
    """Load image"""
    return Image.open(image_path)

def pattern_coloring_color_halftone(img, screen_size=6):
    """
    Color-aware halftone pattern coloring
    Preserves color information while applying pattern
    """
    width, height = img.size
    output = Image.new('RGB', (width, height), 'white')
    
    # Convert to numpy for faster processing
    img_array = np.array(img)
    
    # Process in grid cells
    for y in range(0, height, screen_size):
        for x in range(0, width, screen_size):
            x_end = min(x + screen_size, width)
            y_end = min(y + screen_size, height)
            
            # Extract cell
            cell = img_array[y:y_end, x:x_end]
            
            if cell.size > 0:
                # Calculate average color and brightness
                avg_color = cell.mean(axis=(0, 1)).astype(int)
                gray = np.dot(cell[...,:3], [0.299, 0.587, 0.114])
                avg_brightness = gray.mean()
                
                # Convert brightness to dot size
                dot_radius = int((255 - avg_brightness) / 255 * (screen_size / 2))
                
                if dot_radius > 0:
                    center_x = x + screen_size // 2
                    center_y = y + screen_size // 2
                    
                    # Draw colored dot
                    draw = ImageDraw.Draw(output)
                    draw.ellipse([center_x - dot_radius, center_y - dot_radius,
                                 center_x + dot_radius, center_y + dot_radius],
                                fill=tuple(avg_color))
    
    return output

def pattern_coloring_grayscale_halftone(img, screen_size=6):
    """
    Grayscale halftone - most common in academic papers
    """
    gray = img.convert('L')
    width, height = gray.size
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    
    for y in range(0, height, screen_size):
        for x in range(0, width, screen_size):
            x_end = min(x + screen_size, width)
            y_end = min(y + screen_size, height)
            
            # Calculate average brightness
            cell_pixels = []
            for cy in range(y, y_end):
                for cx in range(x, x_end):
                    cell_pixels.append(gray.getpixel((cx, cy)))
            
            if cell_pixels:
                avg_brightness = sum(cell_pixels) / len(cell_pixels)
                dot_radius = int((255 - avg_brightness) / 255 * (screen_size / 2))
                
                if dot_radius > 0:
                    center_x = x + screen_size // 2
                    center_y = y + screen_size // 2
                    draw.ellipse([center_x - dot_radius, center_y - dot_radius,
                                 center_x + dot_radius, center_y + dot_radius],
                                fill='black')
    
    return output

def pattern_coloring_refined(img, screen_size=6, preserve_color=False):
    """
    Refined pattern coloring with better anti-aliasing
    """
    if preserve_color:
        return pattern_coloring_color_halftone(img, screen_size)
    else:
        return pattern_coloring_grayscale_halftone(img, screen_size)

def main():
    base_dir = Path("/Users/noorkasem/Desktop/noor's version")
    source_image = base_dir / "figure_2" / "kittens.jpeg"
    output_dir = base_dir / "recreated_figures"
    output_dir.mkdir(exist_ok=True)
    
    print(f"Loading source image: {source_image.name}")
    img = load_image(str(source_image))
    
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    print(f"Image size: {img.size}")
    
    # Create refined version - grayscale halftone (most common in academic papers)
    print("\nCreating refined pattern-colored version...")
    result = pattern_coloring_grayscale_halftone(img, screen_size=6)
    
    # Save as the main figure_2.png (overwriting previous)
    output_path = output_dir / "figure_2.png"
    result.save(output_path, quality=95)
    print(f"✓ Saved: {output_path}")
    
    # Also create a color version for comparison
    print("\nCreating color-preserved version...")
    color_result = pattern_coloring_color_halftone(img, screen_size=6)
    color_output = output_dir / "figure_2_color.png"
    color_result.save(color_output, quality=95)
    print(f"✓ Saved: {color_output}")
    
    print("\n✓ Done!")
    print(f"  Main output: {output_path} (grayscale halftone - matches academic paper style)")
    print(f"  Color version: {color_output} (for comparison)")

if __name__ == "__main__":
    main()
