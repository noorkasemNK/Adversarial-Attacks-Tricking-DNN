#!/usr/bin/env python3
"""
Script to recreate figures 2, 3, 6, 7, 8 from the PDF using source images
Applies pattern coloring effects (halftone, stippling, etc.)
"""
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance, ImageOps
import os
import numpy as np
from pathlib import Path
import math

def load_image(image_path):
    """Load image, handling HEIC format"""
    if image_path.lower().endswith(('.heic', '.HEIC')):
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError:
            print(f"Warning: pillow_heif not available, trying to convert HEIC...")
            # Try using sips (macOS built-in) to convert HEIC to JPEG
            import subprocess
            jpeg_path = str(image_path).replace('.heic', '.jpg').replace('.HEIC', '.jpg')
            try:
                subprocess.run(['sips', '-s', 'format', 'jpeg', str(image_path), '--out', jpeg_path], 
                             check=True, capture_output=True)
                image_path = jpeg_path
            except:
                print(f"ERROR: Cannot read HEIC file: {image_path}")
                return None
    return Image.open(image_path)

def halftone_dots(img, dot_size=4, angle=45):
    """Create halftone dot pattern"""
    # Convert to grayscale
    gray = img.convert('L')
    width, height = gray.size
    
    # Create output image
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    
    # Calculate spacing
    spacing = dot_size * 2
    
    # Create halftone pattern
    for y in range(0, height, spacing):
        for x in range(0, width, spacing):
            # Sample brightness from a small area
            x_center = min(x + spacing // 2, width - 1)
            y_center = min(y + spacing // 2, height - 1)
            brightness = gray.getpixel((x_center, y_center))
            
            # Convert brightness to dot size (darker = larger dot)
            # Invert: darker areas get larger dots
            dot_radius = int((255 - brightness) / 255 * dot_size)
            
            if dot_radius > 0:
                draw.ellipse([x - dot_radius, y - dot_radius, 
                             x + dot_radius, y + dot_radius], 
                            fill='black')
    
    return output

def stipple_pattern(img, density=0.3):
    """Create stippling pattern (random dots based on brightness)"""
    gray = img.convert('L')
    width, height = gray.size
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    
    # Convert to numpy for faster processing
    img_array = np.array(gray)
    
    # Create stipple pattern
    dot_size = 2
    spacing = 4
    
    for y in range(0, height, spacing):
        for x in range(0, width, spacing):
            if x < width and y < height:
                brightness = img_array[y, x]
                # Probability of drawing dot based on darkness
                prob = (255 - brightness) / 255 * density
                if np.random.random() < prob:
                    draw.ellipse([x - dot_size, y - dot_size, 
                                 x + dot_size, y + dot_size], 
                                fill='black')
    
    return output

def crosshatch_pattern(img, line_spacing=6):
    """Create crosshatch pattern"""
    gray = img.convert('L')
    width, height = gray.size
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    
    # Horizontal lines
    for y in range(0, height, line_spacing):
        brightness = gray.getpixel((width // 2, y)) if y < height else 128
        line_width = max(1, int((255 - brightness) / 50))
        if line_width > 0:
            draw.line([(0, y), (width, y)], fill='black', width=line_width)
    
    # Vertical lines
    for x in range(0, width, line_spacing):
        brightness = gray.getpixel((x, height // 2)) if x < width else 128
        line_width = max(1, int((255 - brightness) / 50))
        if line_width > 0:
            draw.line([(x, 0), (x, height)], fill='black', width=line_width)
    
    return output

def pattern_overlay(img, pattern_type="dots", intensity=0.5):
    """Apply pattern overlay to image"""
    gray = img.convert('L')
    width, height = img.size
    
    # Create pattern mask
    pattern = Image.new('L', (width, height), 255)
    draw = ImageDraw.Draw(pattern)
    
    if pattern_type == "dots":
        spacing = 8
        for y in range(0, height, spacing):
            for x in range(0, width, spacing):
                brightness = gray.getpixel((min(x, width-1), min(y, height-1)))
                dot_size = max(1, int((255 - brightness) / 40))
                draw.ellipse([x-dot_size, y-dot_size, x+dot_size, y+dot_size], fill=0)
    
    elif pattern_type == "lines_h":
        spacing = 6
        for y in range(0, height, spacing):
            brightness = gray.getpixel((width//2, min(y, height-1)))
            line_width = max(1, int((255 - brightness) / 40))
            draw.line([(0, y), (width, y)], fill=0, width=line_width)
    
    elif pattern_type == "lines_v":
        spacing = 6
        for x in range(0, width, spacing):
            brightness = gray.getpixel((min(x, width-1), height//2))
            line_width = max(1, int((255 - brightness) / 40))
            draw.line([(x, 0), (x, height)], fill=0, width=line_width)
    
    # Convert pattern to RGB and blend with original
    pattern_rgb = Image.new('RGB', (width, height))
    pattern_rgb.paste(pattern, (0, 0))
    
    # Blend with original image
    result = Image.blend(img, pattern_rgb, intensity)
    return result

def halftone_screen(img, screen_size=8):
    """Create halftone screen effect"""
    gray = img.convert('L')
    width, height = gray.size
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    
    for y in range(0, height, screen_size):
        for x in range(0, width, screen_size):
            # Get average brightness in this cell
            cell_pixels = []
            for cy in range(y, min(y + screen_size, height)):
                for cx in range(x, min(x + screen_size, width)):
                    cell_pixels.append(gray.getpixel((cx, cy)))
            
            if cell_pixels:
                avg_brightness = sum(cell_pixels) / len(cell_pixels)
                # Convert to dot size
                dot_radius = int((255 - avg_brightness) / 255 * (screen_size // 2))
                
                if dot_radius > 0:
                    center_x = x + screen_size // 2
                    center_y = y + screen_size // 2
                    draw.ellipse([center_x - dot_radius, center_y - dot_radius,
                                 center_x + dot_radius, center_y + dot_radius],
                                fill='black')
    
    return output

def main():
    base_dir = Path("/Users/noorkasem/Desktop/noor's version")
    
    # Map of figure numbers to source images
    figure_sources = {
        2: base_dir / "figure_2" / "kittens.jpeg",
        3: base_dir / "figure_3" / "window_sunset.heic",
        6: base_dir / "figure_6" / "brooklyn_street.jpeg",
        7: base_dir / "figure_7" / "montana.HEIC",
        8: base_dir / "figure_8" / "pacific_city.jpeg",
    }
    
    # Create output directory
    output_dir = base_dir / "recreated_figures"
    output_dir.mkdir(exist_ok=True)
    
    print("Recreating figures with pattern coloring effects...\n")
    
    for fig_num, source_path in figure_sources.items():
        print(f"Processing Figure {fig_num} from {source_path.name}...")
        
        if not source_path.exists():
            print(f"  ERROR: Source image not found: {source_path}")
            continue
        
        # Load source image
        img = load_image(str(source_path))
        if img is None:
            print(f"  ERROR: Could not load image: {source_path}")
            continue
        
        print(f"  Loaded: {img.size}, mode: {img.mode}")
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Try different pattern effects
        patterns = [
            ("halftone_dots", halftone_dots, {"dot_size": 4}),
            ("halftone_screen", halftone_screen, {"screen_size": 8}),
            ("stipple", stipple_pattern, {"density": 0.3}),
            ("crosshatch", crosshatch_pattern, {"line_spacing": 6}),
            ("pattern_overlay_dots", lambda img: pattern_overlay(img, "dots", 0.5), {}),
            ("pattern_overlay_lines_h", lambda img: pattern_overlay(img, "lines_h", 0.5), {}),
            ("pattern_overlay_lines_v", lambda img: pattern_overlay(img, "lines_v", 0.5), {}),
        ]
        
        # Create the main output (try halftone first as it's most common)
        try:
            result = halftone_screen(img, screen_size=6)
            output_path = output_dir / f"figure_{fig_num}.png"
            result.save(output_path)
            print(f"  ✓ Saved: {output_path}")
        except Exception as e:
            print(f"  ERROR creating figure: {e}")
    
    print("\n✓ Done! Check the 'recreated_figures' folder for results.")

if __name__ == "__main__":
    main()
