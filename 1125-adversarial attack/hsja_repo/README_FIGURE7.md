# Creating Figure 7-Style Trajectory Visualizations

## ✅ Answer: **NO, you don't need to provide image links!**

The HSJA repository **automatically loads CIFAR-10 images** from Keras datasets. You don't need to provide any image links or files!

## What Figure 7 Shows

Figure 7 from the ResearchGate paper shows:
- **10 columns**: Initialization, then 8 query checkpoints (100, 200, 500, 1K, 2K, 5K, 10K, 25K queries), then Original
- **Multiple rows**: Different images from CIFAR-10 and ImageNet
- **Two attack types**: Untargeted and Targeted
- **Two datasets**: CIFAR-10 and ImageNet

## Setup

### 1. Install Dependencies

```bash
cd "/Users/noorkasem/adversial attack/hsja_repo"
source ../venv/bin/activate
pip install tensorflow==1.15.0 keras==2.2.4 scipy numpy
```

**Note:** The original code uses TensorFlow 1.x. If you have TensorFlow 2.x, you may need to adjust imports or use TensorFlow 1.x.

### 2. Run Figure 7-Style Attack

```bash
# Untargeted L2 attack on 5 samples (creates trajectory visualizations)
python main_figure7.py --constraint l2 --attack_type untargeted --num_samples 5 --num_iterations 200

# Targeted L2 attack
python main_figure7.py --constraint l2 --attack_type targeted --num_samples 5 --num_iterations 200

# Linf attack
python main_figure7.py --constraint linf --attack_type untargeted --num_samples 5 --num_iterations 200
```

### 3. View Results

Results will be saved to:
```
cifar10resnet/trajectories/
  - untargeted_l2_00.jpg
  - untargeted_l2_01.jpg
  - untargeted_l2_02.jpg
  ...
```

Each image shows the trajectory:
**[Init] | [100] | [200] | [500] | [1K] | [2K] | [5K] | [10K] | [25K] | [Original]**

## How It Works

1. **Automatically loads CIFAR-10** - No image input needed!
2. **Tracks query counts** - Counts each model prediction call
3. **Saves at checkpoints** - Captures images at 100, 200, 500, 1K, 2K, 5K, 10K, 25K queries
4. **Creates grid visualization** - Similar to Figure 7 layout

## Command Options

```bash
python main_figure7.py \
  --constraint l2 \          # l2 or linf
  --attack_type untargeted \  # targeted or untargeted
  --num_samples 5 \          # Number of images to attack
  --num_iterations 200        # More iterations = more queries = better trajectories
```

## Troubleshooting

If you get TensorFlow version errors:
```bash
pip install tensorflow==1.15.0
```

If you get scipy.misc errors:
```bash
pip install scipy==1.2.0
# Or use: from scipy.misc import imsave
# Or use: from imageio import imsave
```

## Expected Output

After running, you'll see:
- Progress messages showing query checkpoints reached
- Trajectory images in `cifar10resnet/trajectories/`
- Each image showing the progression from initialization to final adversarial image

The images will look similar to Figure 7, showing how the adversarial perturbation evolves at different query counts!


