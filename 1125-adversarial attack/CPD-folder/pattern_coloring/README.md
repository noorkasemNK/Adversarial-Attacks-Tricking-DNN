# Pattern Coloring Experiment

This folder contains code and resources for recreating **Figure 1** results from the research paper:

**"Probabilistic Color-by-Numbers: Suggesting Pattern Colorizations Using Factor Graphs"**  
by Sharon Lin, Daniel Ritchie, Matthew Fisher, and Pat Hanrahan (Stanford University)

## Overview

This project implements an automatic pattern colorization system that takes an uncolored pattern template and generates aesthetically pleasing color suggestions. The implementation recreates the three-panel visualization shown in Figure 1 of the paper:

1. **Input Pattern** (left): The original uncolored pattern template
2. **Sampled Colorings** (middle): Colorizations generated using a compatibility-based algorithm
3. **Random Colorings** (right): Random color assignments for comparison

## Files in This Folder

### Core Files

- **`pattern_coloring.py`** - Main script that implements the pattern colorization algorithm
  - Loads HEIC/HEIF and other image formats
  - Extracts pattern regions using edge detection and segmentation
  - Generates harmonious color palettes
  - Applies color compatibility rules to create sampled colorings
  - Produces the three-panel Figure 1-style visualization

- **`IMG_4961.heic`** - Input image (pattern template) to be colorized

- **`patternColoring.pdf`** - The original research paper describing the methodology

### Output Files

- **`figure1_results.png`** - Generated output showing the three-panel comparison (Input Pattern | Sampled Colorings | Random Colorings)

### Utility Files

- **`extract_pdf_info.py`** - Helper script to extract text from the PDF for reference

## How It Works

The pattern colorization process involves several steps:

1. **Pattern Region Extraction**: 
   - Converts the input image to grayscale
   - Uses edge detection (Canny) to identify distinct regions
   - Applies contour detection and region filling
   - Falls back to connected components or grid-based segmentation if needed

2. **Color Palette Generation**:
   - Creates harmonious color palettes using HSV color space
   - Ensures good color distribution across the hue spectrum

3. **Color Assignment**:
   - **Sampled Method**: Uses color compatibility scoring to assign colors that work well together
   - **Random Method**: Randomly assigns colors from the palette for comparison

4. **Color Compatibility**:
   - Converts colors to LAB color space for perceptually uniform distance calculations
   - Scores color combinations based on harmony principles
   - Prefers moderate color distances (not too similar, not too different)

## Usage

### Prerequisites

Install the required Python packages:

```bash
pip install numpy matplotlib pillow pillow-heif opencv-python scikit-learn scipy pdfplumber
```

### Running the Script

To generate Figure 1-style results for your image:

```bash
python3 pattern_coloring.py
```

The script will:
1. Load `IMG_4961.heic`
2. Extract pattern regions
3. Generate sampled and random colorings
4. Save the results to `figure1_results.png`

### Customizing

You can modify the script to:
- Use a different input image (change `image_path` in the `main` section)
- Adjust color palette size
- Modify color compatibility parameters
- Change output filename or resolution

## Algorithm Details

This implementation is a **simplified version** of the full factor graph model described in the paper. The original paper uses:

- **Factor Graphs**: Probabilistic graphical models to encode complex distributions
- **Markov Chain Monte Carlo (MCMC)**: For sampling diverse colorings
- **Trained Models**: Learned from example patterns colored by human artists
- **Spatial Features**: Considers relationships between pattern regions

This implementation focuses on:
- **Color Compatibility**: Basic harmony rules using LAB color space
- **Greedy Assignment**: Sequential color assignment based on compatibility scores
- **Region Extraction**: Multiple fallback methods for robust pattern detection

## Results

The output (`figure1_results.png`) shows a side-by-side comparison demonstrating that the sampled colorings (middle panel) produce more aesthetically pleasing results compared to random assignments (right panel), similar to the findings in the original paper.

## References

- **Paper**: "Probabilistic Color-by-Numbers: Suggesting Pattern Colorizations Using Factor Graphs"
- **Authors**: Sharon Lin, Daniel Ritchie, Matthew Fisher, Pat Hanrahan
- **Institution**: Stanford University
- **Website**: COLOURlovers (http://www.colourlovers.com/) - source of pattern examples

## Notes

- The implementation uses a simplified approach compared to the full factor graph model
- For production use, consider implementing the full MCMC sampling and trained models from the paper
- The region extraction works best with clear line-art patterns or well-segmented images
- HEIC/HEIF format support requires the `pillow-heif` library
