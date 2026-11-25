# Where Are The Results?

## Results Location

### Figure 7-Style Trajectories (`main_figure7.py`):
```
cifar10resnet/trajectories/
  ├── untargeted_l2_00.jpg    # First sample trajectory
  ├── untargeted_l2_01.jpg    # Second sample trajectory
  ├── untargeted_l2_02.jpg    # Third sample trajectory
  └── ...
```

### Original Script (`main.py`):
```
cifar10resnet/figs/
  ├── untargeted-l2-0.jpg     # Original | Perturbed
  ├── untargeted-l2-1.jpg
  └── ...
```

## Current Status

The script hasn't run successfully yet due to TensorFlow compatibility issues.

**The code was written for TensorFlow 1.x / Keras 2.x**, but you have TensorFlow 2.x / Keras 3.x installed.

## Quick Fix Options

### Option 1: Use TensorFlow 1.x Compatibility Mode

Try installing tensorflow 1.x compatibility:
```bash
pip install tensorflow==1.15.0  # May not work on newer systems
```

### Option 2: Check if Results Already Exist

```bash
cd "/Users/noorkasem/adversial attack/hsja_repo"
ls -la cifar10resnet/figs/ 2>/dev/null || echo "No results yet"
ls -la cifar10resnet/trajectories/ 2>/dev/null || echo "No results yet"
```

### Option 3: View Full Path

```bash
cd "/Users/noorkasem/adversial attack/hsja_repo"
find . -name "*.jpg" -type f 2>/dev/null
```

## Expected Output

Once the script runs successfully, you'll see:
- **Figure 7 script**: Grid showing [Init | 100 | 200 | 500 | 1K | 2K | 5K | 10K | 25K | Original]
- **Original script**: Side-by-side [Original | Perturbed]

## To Run Successfully

You need to fix TensorFlow compatibility issues first. The code uses:
- `keras.objectives` (removed in Keras 3.x)
- `tf.placeholder` (removed in TF 2.x)
- `K.get_session()` (removed in TF 2.x)

These need to be updated for TensorFlow 2.x compatibility.

