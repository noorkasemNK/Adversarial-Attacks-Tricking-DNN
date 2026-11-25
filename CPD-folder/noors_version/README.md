# Pattern Coloring Figure Recreation

This project recreates figures 2, 3, 6, 7, and 8 from a pattern coloring PDF using source images and applying halftone pattern effects.

## Project Summary

**What it is:** This project is a computational pipeline that recreates pattern-colored figures from the academic paper *patternColoring.pdf*. It takes five source photographs (e.g., `kittens.jpeg`, `window_sunset.heic`, `brooklyn_street.jpeg`, etc.) stored in numbered folders and produces stylized versions that match the halftone-style figures shown in the PDF.

**How it works:** Each image is first converted to grayscale via the standard luminance formula \(L = 0.299R + 0.587G + 0.114B\). The image is then tiled into a grid of square cells of side length \(s\) (the *screen size*, typically 6–8 pixels). For each cell \(C\), the mean brightness \(\bar{\mu} = \frac{1}{|C|}\sum_{(x,y) \in C} L(x,y)\) is computed. A circular dot is drawn at the cell center with radius \(r = \lfloor \frac{255 - \bar{\mu}}{255} \cdot \frac{s}{2} \rfloor\); darker regions therefore yield larger dots, and lighter regions smaller or no dots, producing a halftone pattern on a white background. Optional variants include stippling (dot placement with probability \(p = \frac{255 - L}{255} \cdot \rho\) for density \(\rho\)) and pattern overlays blended with the original image.

**Results:** The pipeline outputs PNG figures (e.g., `figure_2.png` through `figure_8.png`) in the `recreated_figures/` folder. Each output is a halftone rendering of the corresponding source image, visually aligned with the style of the PDF figures. Additional variants (fine/coarse halftone, color-preserving dots) are available for comparison.

**Purpose:** The goal is to reproduce the paper’s pattern-coloring aesthetic for the given photos—supporting reproducibility, figure comparison, and reuse of the same visual style on custom imagery—without manually recreating the figures by hand.

### One-Paragraph Description

This project recreates figures 2, 3, 6, 7, and 8 from the pattern-coloring paper using five source images (e.g., `kittens.jpeg`, `window_sunset.heic`) stored in per-figure folders. Each photo is converted to grayscale with \(L = 0.299R + 0.587G + 0.114B\), tiled into a grid of cells of size \(s\), and for each cell the mean brightness \(\bar{\mu}\) is computed. Dots are drawn at cell centers with radius \(r = \lfloor (255 - \bar{\mu})/255 \cdot s/2 \rfloor\), so darker areas produce larger dots and lighter areas smaller ones, yielding a halftone pattern on white. The pipeline writes PNG outputs to `recreated_figures/` (e.g., `figure_2.png`), matching the PDF’s visual style. The purpose is to reproduce the paper’s pattern-coloring results on custom imagery for reproducibility, comparison, and reuse without manual redrawing.

## Project Structure

```
noor's version/
├── figure_2/
│   └── kittens.jpeg
├── figure_3/
│   └── window_sunset.heic
├── figure_6/
│   └── brooklyn_street.jpeg
├── figure_7/
│   └── montana.HEIC
├── figure_8/
│   └── pacific_city.jpeg
├── patternColoring.pdf
├── recreate_figures.py
├── recreate_figures_comprehensive.py
├── recreated_figures/
│   ├── figure_2.png
│   ├── figure_3.png
│   ├── figure_6.png
│   ├── figure_7.png
│   └── figure_8.png
└── README.md
```

## Overview

The scripts process source images and apply pattern coloring effects (specifically halftone screen patterns) to recreate the figures shown in `patternColoring.pdf`. Each figure is converted from its original format (JPEG or HEIC) and transformed using a halftone screen technique that creates a pattern of dots based on image brightness.

## Requirements

### Python Packages
- `Pillow` (PIL) - Image processing
- `numpy` - Array operations
- `pdfplumber` - PDF text extraction (optional, for analysis)
- `pillow_heif` - HEIC image support (optional, falls back to macOS `sips`)

### System Requirements
- macOS (for HEIC conversion using `sips` command-line tool)
- Python 3.6+

### Installation

```bash
pip install Pillow numpy pdfplumber
```

For HEIC support (optional):
```bash
pip install pillow-heif
```

## Usage

### Basic Usage

Run the main script to recreate all figures:

```bash
python3 recreate_figures.py
```

This will:
1. Load each source image from the respective `figure_X/` folders
2. Apply halftone screen pattern coloring
3. Save the recreated figures to `recreated_figures/` folder

### Output

The script generates PNG images in the `recreated_figures/` directory:
- `figure_2.png` - Recreated from `kittens.jpeg`
- `figure_3.png` - Recreated from `window_sunset.heic`
- `figure_6.png` - Recreated from `brooklyn_street.jpeg`
- `figure_7.png` - Recreated from `montana.HEIC`
- `figure_8.png` - Recreated from `pacific_city.jpeg`

## Pattern Coloring Technique

The script uses a **halftone screen** pattern that:
- Converts images to grayscale
- Divides the image into a grid of cells
- Calculates average brightness for each cell
- Draws circular dots with sizes proportional to darkness
- Darker areas = larger dots, lighter areas = smaller dots

This creates a stylized pattern coloring effect similar to traditional printing techniques.

## Scripts

### `recreate_figures.py`
Main script that recreates all 5 figures using halftone screen patterns. This is the primary script to use.

### `recreate_figures_comprehensive.py`
Extended version with multiple pattern variations (fine/coarse halftone, stippling, crosshatch, etc.). Useful for experimenting with different pattern styles.

## Image Format Support

- **JPEG**: Direct support via Pillow
- **HEIC**: 
  - Uses `pillow_heif` if available
  - Falls back to macOS `sips` command-line tool for conversion
  - Automatically converts to JPEG if needed

## Notes

- The halftone screen size is set to 8 pixels by default, which provides a good balance between detail and pattern visibility
- HEIC files are automatically handled on macOS using the built-in `sips` tool if `pillow_heif` is not installed
- All output images are saved as PNG format for lossless quality

## Troubleshooting

### HEIC Files Not Loading
If HEIC files fail to load:
1. Install `pillow-heif`: `pip install pillow-heif`
2. Or ensure you're on macOS (for `sips` fallback)

### Missing Dependencies
Install required packages:
```bash
pip install -r requirements.txt
```

(Note: Create a `requirements.txt` with: `Pillow`, `numpy`, `pdfplumber`)

## Author

Created to recreate pattern coloring figures from source images.
