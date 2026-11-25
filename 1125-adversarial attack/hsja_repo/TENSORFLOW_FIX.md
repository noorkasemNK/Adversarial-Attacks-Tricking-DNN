# TensorFlow 2.x Compatibility Fixes

## ✅ Fixed Issues

I've fixed the TensorFlow compatibility issues to make the code work with TensorFlow 2.x / Keras 3.x:

### 1. **build_model.py** - Fixed TF 1.x → 2.x compatibility:
   - ✅ Added `tf.compat.v1` for TensorFlow 2.x compatibility
   - ✅ Disabled eager execution for TF 2.x
   - ✅ Fixed `keras.objectives` import (removed in Keras 3.x)
   - ✅ Fixed `tf.placeholder` → `tf.compat.v1.placeholder`
   - ✅ Fixed `K.get_session()` → `tf.compat.v1.keras.backend.get_session()`
   - ✅ Fixed `tf.gradients` → `tf.compat.v1.gradients`
   - ✅ Fixed optimizer `lr` parameter → `learning_rate` for newer Keras

### 2. **load_data.py** - Fixed SSL certificate issue:
   - ✅ Added SSL certificate fix for CIFAR-10 download

## How to Use

Now you can run the script with TensorFlow 2.x:

```bash
cd "/Users/noorkasem/adversial attack/hsja_repo"
source ../venv/bin/activate

# Run Figure 7-style attack
python3 main_figure7.py --constraint l2 --attack_type untargeted --num_samples 5 --num_iterations 200
```

## What Was Changed

### Before (TensorFlow 1.x):
```python
from keras.objectives import binary_crossentropy
self.y_ph = tf.placeholder(tf.float32, shape=[...])
sess = K.get_session()
grads = tf.gradients(...)
```

### After (TensorFlow 2.x compatible):
```python
# TensorFlow 2.x compatibility
if hasattr(tf, 'compat'):
    tf.compat.v1.disable_eager_execution()
    tf1 = tf.compat.v1

# Try/except for imports
try:
    from keras.objectives import binary_crossentropy
except ImportError:
    from keras.losses import binary_crossentropy

# Use compat.v1 APIs
self.y_ph = tf1.placeholder(tf.float32, shape=[...])
sess = tf1.keras.backend.get_session()
grads = tf1.gradients(...)
```

## Results Location

Once the script runs successfully, results will be in:

```
cifar10resnet/trajectories/
  ├── untargeted_l2_00.jpg
  ├── untargeted_l2_01.jpg
  └── ...
```

## Note

The script will:
1. Download CIFAR-10 automatically (fixed SSL issue)
2. Load the pre-trained ResNet model
3. Run attacks and save trajectory visualizations
4. Create Figure 7-style grids showing progression at different query counts

## Testing

To test if it works:

```bash
python3 main_figure7.py --constraint l2 --attack_type untargeted --num_samples 1 --num_iterations 10
```

This will run a quick test with just 1 sample and 10 iterations.


