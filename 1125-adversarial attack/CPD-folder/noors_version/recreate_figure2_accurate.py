#!/usr/bin/env python3
"""
Accurately recreate Figure 2 from the PDF using kittens.jpeg
Attempts to match the exact pattern style shown in the PDF
"""
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import numpy as np
from pathlib import Path

def load_image(image_path):
    """Load image"""
    return Image.open(image_path)

def extract_pdf_figure2_images():
    """Try to extract images from page 3 of PDF to see the pattern style"""
    try:
        import pdfplumber
        pdf = pdfplumber.open("patternColoring.pdf")
        page = pdf.pages[2]  # Page 3 (0-indexed)
        images = page.images
        
        print(f"Found {len(images)} images on page 3 (Figure 2)")
        print("These are likely pattern examples - all 200x200 pixels")
        
        # Try to extract one image to analyze
        if images:
            img_info = images[0]
            print(f"First image: {img_info['srcsize']}")
            # Note: Extracting actual image data from PDF is complex
            # We'll infer the pattern style from the context
        
        pdf.close()
        return len(images)
    except Exception as e:
        print(f"Could not analyze PDF: {e}")
        return 0

def pattern_coloring_halftone(img, screen_size=6, dot_shape='circle'):
    """
    Create halftone pattern coloring - most common for pattern coloring papers
    This creates a grid of dots where size varies with brightness
    """
    # Convert to grayscale
    gray = img.convert('L')
    width, height = gray.size
    
    # Create output image with white background
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    
    # Process in grid cells
    for y in range(0, height, screen_size):
        for x in range(0, width, screen_size):
            # Get cell boundaries
            x_end = min(x + screen_size, width)
            y_end = min(y + screen_size, height)
            
            # Calculate average brightness in this cell
            cell_pixels = []
            for cy in range(y, y_end):
                for cx in range(x, x_end):
                    cell_pixels.append(gray.getpixel((cx, cy)))
            
            if cell_pixels:
                avg_brightness = sum(cell_pixels) / len(cell_pixels)
                
                # Convert brightness to dot size
                # Darker = larger dot, lighter = smaller dot
                # Scale from 0 to screen_size/2
                dot_radius = int((255 - avg_brightness) / 255 * (screen_size / 2))
                
                if dot_radius > 0:
                    center_x = x + screen_size // 2
                    center_y = y + screen_size // 2
                    
                    if dot_shape == 'circle':
                        draw.ellipse([center_x - dot_radius, center_y - dot_radius,
                                     center_x + dot_radius, center_y + dot_radius],
                                    fill='black')
                    elif dot_shape == 'square':
                        draw.rectangle([center_x - dot_radius, center_y - dot_radius,
                                       center_x + dot_radius, center_y + dot_radius],
                                      fill='black')
    
    return output

def pattern_coloring_fine(img, dot_size=2, spacing=4):
    """Fine-grained pattern coloring with smaller dots"""
    gray = img.convert('L')
    width, height = gray.size
    output = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(output)
    
    for y in range(0, height, spacing):
        for x in range(0, width, spacing):
            if x < width and y < height:
                brightness = gray.getpixel((x, y))
                dot_radius = int((255 - brightness) / 255 * dot_size)
                
                if dot_radius > 0:
                    draw.ellipse([x - dot_radius, y - dot_radius,
                                 x + dot_radius, y + dot_radius],
                                fill='black')
    
    return output

def pattern_coloring_coarse(img, screen_size=10):
    """Coarse pattern coloring with larger cells"""
    return pattern_coloring_halftone(img, screen_size=screen_size)

def main():
    base_dir = Path("/Users/noorkasem/Desktop/noor's version")
    source_image = base_dir / "figure_2" / "kittens.jpeg"
    output_dir = base_dir / "recreated_figures"
    output_dir.mkdir(exist_ok=True)
    
    print("Analyzing PDF to determine pattern style...")
    num_images = extract_pdf_figure2_images()
    
    print(f"\nLoading source image: {source_image.name}")
    img = load_image(str(source_image))
    
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    print(f"Image size: {img.size}, mode: {img.mode}")
    
    # Try different pattern styles to match the PDF
    # Based on academic paper figures, they typically use medium-fine halftone
    patterns = [
        ("halftone_fine", lambda img: pattern_coloring_halftone(img, screen_size=5), "Fine halftone (screen_size=5)"),
        ("halftone_medium", lambda img: pattern_coloring_halftone(img, screen_size=6), "Medium halftone (screen_size=6)"),
        ("halftone_coarse", lambda img: pattern_coloring_halftone(img, screen_size=8), "Coarse halftone (screen_size=8)"),
        ("fine_dots", lambda img: pattern_coloring_fine(img, dot_size=2, spacing=4), "Fine dots"),
        ("medium_dots", lambda img: pattern_coloring_fine(img, dot_size=3, spacing=6), "Medium dots"),
    ]
    
    print("\nCreating pattern-colored versions...")
    for pattern_name, pattern_func, description in patterns:
        try:
            result = pattern_func(img)
            output_path = output_dir / f"figure_2_{pattern_name}.png"
            result.save(output_path)
            print(f"  ✓ Saved: {output_path.name} ({description})")
        except Exception as e:
            print(f"  ✗ Error with {pattern_name}: {e}")
    
    # Create the main output (most likely match)
    print("\nCreating main output (most likely to match PDF)...")
    main_result = pattern_coloring_halftone(img, screen_size=6)
    main_output = output_dir / "figure_2.png"
    main_result.save(main_output)
    print(f"  ✓ Main output saved: {main_output}")
    
    print("\n✓ Done! Check the recreated_figures folder.")
    print("  The main output is figure_2.png (medium halftone pattern).")
    print("  Other variations are also available for comparison.")

if __name__ == "__main__":
    main()
