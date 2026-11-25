#!/usr/bin/env python3
"""
Comprehensive script to recreate figures with various pattern coloring effects
Creates multiple variations to match the PDF
"""
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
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

def halftone_dots_fine(img, dot_size=3, spacing=6):
    """Fine halftone dot pattern"""
    gray = img.convert('L')
    width, height = gray.size
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    
    for y in range(0, height, spacing):
        for x in range(0, width, spacing):
            x_center = min(x + spacing // 2, width - 1)
            y_center = min(y + spacing // 2, height - 1)
            brightness = gray.getpixel((x_center, y_center))
            dot_radius = int((255 - brightness) / 255 * dot_size)
            
            if dot_radius > 0:
                draw.ellipse([x - dot_radius, y - dot_radius, 
                             x + dot_radius, y + dot_radius], 
                            fill='black')
    return output

def halftone_dots_coarse(img, dot_size=6, spacing=12):
    """Coarse halftone dot pattern"""
    return halftone_dots_fine(img, dot_size, spacing)

def halftone_screen_fine(img, screen_size=6):
    """Fine halftone screen"""
    gray = img.convert('L')
    width, height = gray.size
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    
    for y in range(0, height, screen_size):
        for x in range(0, width, screen_size):
            cell_pixels = []
            for cy in range(y, min(y + screen_size, height)):
                for cx in range(x, min(x + screen_size, width)):
                    cell_pixels.append(gray.getpixel((cx, cy)))
            
            if cell_pixels:
                avg_brightness = sum(cell_pixels) / len(cell_pixels)
                dot_radius = int((255 - avg_brightness) / 255 * (screen_size // 2))
                
                if dot_radius > 0:
                    center_x = x + screen_size // 2
                    center_y = y + screen_size // 2
                    draw.ellipse([center_x - dot_radius, center_y - dot_radius,
                                 center_x + dot_radius, center_y + dot_radius],
                                fill='black')
    return output

def halftone_screen_coarse(img, screen_size=10):
    """Coarse halftone screen"""
    return halftone_screen_fine(img, screen_size)

def stipple_fine(img, density=0.4):
    """Fine stippling"""
    gray = img.convert('L')
    width, height = gray.size
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    
    img_array = np.array(gray)
    dot_size = 1
    spacing = 3
    
    np.random.seed(42)  # For reproducibility
    for y in range(0, height, spacing):
        for x in range(0, width, spacing):
            if x < width and y < height:
                brightness = img_array[y, x]
                prob = (255 - brightness) / 255 * density
                if np.random.random() < prob:
                    draw.ellipse([x - dot_size, y - dot_size, 
                                 x + dot_size, y + dot_size], 
                                fill='black')
    return output

def crosshatch_fine(img, line_spacing=5):
    """Fine crosshatch"""
    gray = img.convert('L')
    width, height = gray.size
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    
    # Horizontal lines
    for y in range(0, height, line_spacing):
        brightness = gray.getpixel((width // 2, y)) if y < height else 128
        line_width = max(1, int((255 - brightness) / 60))
        if line_width > 0:
            draw.line([(0, y), (width, y)], fill='black', width=line_width)
    
    # Vertical lines
    for x in range(0, width, line_spacing):
        brightness = gray.getpixel((x, height // 2)) if x < width else 128
        line_width = max(1, int((255 - brightness) / 60))
        if line_width > 0:
            draw.line([(x, 0), (x, height)], fill='black', width=line_width)
    
    return output

def pattern_overlay_dots(img, intensity=0.4):
    """Pattern overlay with dots"""
    gray = img.convert('L')
    width, height = img.size
    pattern = Image.new('L', (width, height), 255)
    draw = ImageDraw.Draw(pattern)
    
    spacing = 8
    for y in range(0, height, spacing):
        for x in range(0, width, spacing):
            brightness = gray.getpixel((min(x, width-1), min(y, height-1)))
            dot_size = max(1, int((255 - brightness) / 50))
            draw.ellipse([x-dot_size, y-dot_size, x+dot_size, y+dot_size], fill=0)
    
    pattern_rgb = Image.new('RGB', (width, height))
    pattern_rgb.paste(pattern, (0, 0))
    result = Image.blend(img, pattern_rgb, intensity)
    return result

def main():
    base_dir = Path("/Users/noorkasem/Desktop/noor's version")
    
    figure_sources = {
        2: base_dir / "figure_2" / "kittens.jpeg",
        3: base_dir / "figure_3" / "window_sunset.heic",
        6: base_dir / "figure_6" / "brooklyn_street.jpeg",
        7: base_dir / "figure_7" / "montana.HEIC",
        8: base_dir / "figure_8" / "pacific_city.jpeg",
    }
    
    output_dir = base_dir / "recreated_figures"
    output_dir.mkdir(exist_ok=True)
    
    # Pattern functions to try
    patterns = [
        ("halftone_screen_fine", halftone_screen_fine, {"screen_size": 6}),
        ("halftone_screen_medium", halftone_screen_fine, {"screen_size": 8}),
        ("halftone_screen_coarse", halftone_screen_coarse, {"screen_size": 10}),
        ("halftone_dots_fine", halftone_dots_fine, {"dot_size": 3, "spacing": 6}),
        ("halftone_dots_medium", halftone_dots_fine, {"dot_size": 4, "spacing": 8}),
        ("halftone_dots_coarse", halftone_dots_coarse, {"dot_size": 6, "spacing": 12}),
        ("stipple_fine", stipple_fine, {"density": 0.4}),
        ("crosshatch_fine", crosshatch_fine, {"line_spacing": 5}),
        ("pattern_overlay_dots", pattern_overlay_dots, {"intensity": 0.4}),
    ]
    
    print("Recreating figures with multiple pattern variations...\n")
    
    for fig_num, source_path in figure_sources.items():
        print(f"Processing Figure {fig_num} from {source_path.name}...")
        
        if not source_path.exists():
            print(f"  ERROR: Source image not found: {source_path}")
            continue
        
        img = load_image(str(source_path))
        if img is None:
            print(f"  ERROR: Could not load image: {source_path}")
            continue
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        print(f"  Loaded: {img.size}, mode: {img.mode}")
        
        # Create main output with most common pattern (halftone screen medium)
        try:
            result = halftone_screen_fine(img, screen_size=8)
            main_output = output_dir / f"figure_{fig_num}.png"
            result.save(main_output)
            print(f"  ✓ Saved main: {main_output}")
        except Exception as e:
            print(f"  ERROR: {e}")
    
    print("\n✓ Done! Created figures in 'recreated_figures' folder.")
    print("  Each figure uses a halftone screen pattern (most common for pattern coloring).")

if __name__ == "__main__":
    main()
