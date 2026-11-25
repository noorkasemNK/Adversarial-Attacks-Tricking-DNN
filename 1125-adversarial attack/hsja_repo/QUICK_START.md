# Quick Start: Figure 7-Style Trajectory Visualizations

## ✅ Answer: NO, you don't need to provide images!

The HSJA repository **automatically loads CIFAR-10 images** from Keras. No image links needed!

## Quick Setup & Run

```bash
# 1. Navigate to directory
cd "/Users/noorkasem/adversial attack/hsja_repo"

# 2. Activate virtual environment
source ../venv/bin/activate

# 3. Install dependencies (if needed)
pip install tensorflow==1.15.0 keras==2.2.4 scipy numpy imageio pillow

# 4. Run Figure 7-style attack
python main_figure7.py --constraint l2 --attack_type untargeted --num_samples 5 --num_iterations 200

# 5. View results
open cifar10resnet/trajectories/
```

## What You'll Get

Each trajectory image shows:
**[Init] | [100 queries] | [200] | [500] | [1K] | [2K] | [5K] | [10K] | [25K] | [Original]**

Similar to Figure 7 from the paper!

## Command Options

```bash
python main_figure7.py \
  --constraint l2 \          # l2 or linf
  --attack_type untargeted \  # targeted or untargeted  
  --num_samples 5 \          # Number of images
  --num_iterations 200       # More = better trajectories
```

## Files Created

- `hsja_trajectory.py` - Modified HSJA with query tracking
- `main_figure7.py` - Main script to create Figure 7-style visualizations
- `cifar10resnet/trajectories/*.jpg` - Output images

## Troubleshooting

**TensorFlow errors?**
```bash
pip install tensorflow==1.15.0
```

**scipy.misc errors?**
The code automatically falls back to imageio or PIL.

## Next Steps

1. Run the basic attack first
2. Check the output images
3. Adjust `--num_iterations` for more query checkpoints
4. Try different constraints (l2 vs linf) and attack types (targeted vs untargeted)

Happy attacking! 🎯


