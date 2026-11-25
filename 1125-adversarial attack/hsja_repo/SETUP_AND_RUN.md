# HSJA Setup and Run Guide

## Answer to Your Question: **NO, you don't need to provide image links!**

The HSJA repository **automatically loads CIFAR-10 images** from Keras datasets. You don't need to provide any image links or files - it uses built-in datasets!

## Quick Start

### 1. Install Dependencies

```bash
cd "/Users/noorkasem/adversial attack/hsja_repo"
source ../venv/bin/activate  # Use your existing venv
pip install tensorflow==1.15.0 keras==2.2.4 scipy numpy
```

**Note:** The original code uses TensorFlow 1.x. You may need to adjust if using TensorFlow 2.x.

### 2. Run Basic Attack (Simple Version)

```bash
# Untargeted L2 attack on 5 samples
python main.py --constraint l2 --attack_type untargeted --num_samples 5

# Results will be in: cifar10resnet/figs/
```

### 3. To Create Figure 7-Style Trajectories

The repository saves final results. To create trajectory visualizations like Figure 7, you would need to:

1. **Modify the code** to save intermediate results at different query counts
2. **Or use the existing output** and create a grid visualization

## What Figure 7 Shows

Figure 7 shows:
- **10 columns**: initialization, then 8 query checkpoints (100, 200, 500, 1K, 2K, 5K, 10K, 25K), then original
- **Multiple rows**: Different images from CIFAR-10 and ImageNet
- **Two attack types**: Untargeted and Targeted
- **Two datasets**: CIFAR-10 and ImageNet

## Current Repository Capabilities

✅ **What it does:**
- Automatically loads CIFAR-10 images
- Runs HopSkipJumpAttack
- Saves final adversarial images
- Includes pre-trained ResNet model

❌ **What it doesn't do (yet):**
- Save intermediate trajectory checkpoints
- Create multi-column visualization grids
- Support ImageNet (only CIFAR-10)

## To Create Figure 7-Style Output

You would need to modify `hsja.py` to:
1. Track query count during attack
2. Save images at query checkpoints (100, 200, 500, etc.)
3. Create a grid visualization script

Or use the existing output and create a visualization script that arranges the images in a grid format.

## Files Created

- `cifar10resnet/figs/untargeted-l2-0.jpg` - First sample
- `cifar10resnet/figs/untargeted-l2-1.jpg` - Second sample
- etc.

Each image shows: `[Original Image] | [Perturbed Image]`

## Next Steps

1. **Try the basic attack first:**
   ```bash
   python main.py --constraint l2 --attack_type untargeted --num_samples 3
   ```

2. **Check the results:**
   ```bash
   ls -lh cifar10resnet/figs/
   ```

3. **If you want Figure 7-style trajectories**, I can help you modify the code to capture intermediate results!


