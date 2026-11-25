# Running Experiments - Guide

## Issue You Encountered

The terminal appeared to do nothing because the program is running, but it may:
1. Take time to load (especially on first run)
2. Be processing the data silently
3. Need some time before showing output

## Current Fix Applied

I've temporarily disabled XGBoost (which requires OpenMP runtime) and set up the framework to use DNN classifier instead.

## What to Expect

When running `python3 repocode.py config/test_config.yaml -c dnn`:

1. **Initial Setup** (may take 30-60 seconds on first run):
   - Loading datasets
   - Initializing neural network
   - Setting up the experiment

2. **Training Phase**:
   - Training the classifier on each fold
   - Showing progress bars

3. **Attack Phase**:
   - Running PGD attacks
   - Showing attack progress

4. **Results**:
   - Outputs will be saved to `result/` directory
   - YAML files with detailed metrics

## How to Run with Progress Display

### Option 1: Run in foreground with output
```bash
cd "/Users/noorkasem/adversial attack"
source venv/bin/activate
python3 repocode.py config/test_config.yaml -c dnn 2>&1 | tee experiment.log
```

This will:
- Show all output in terminal
- Save output to `experiment.log` file

### Option 2: Run in background and check results
```bash
cd "/Users/noorkasem/adversial attack"
source venv/bin/activate
nohup python3 repocode.py config/test_config.yaml -c dnn > experiment.log 2>&1 &

# Check progress
tail -f experiment.log

# Check if results generated
ls -lh result/
```

### Option 3: Run with simpler configuration
Use even simpler settings for faster results:
```bash
python3 repocode.py config/test_config.yaml -c dnn -i 5
```

## Checking Progress

While experiment runs, check:
```bash
# See if results being generated
ls -lh result/

# Check running process
ps aux | grep python

# Monitor CPU/memory
top
```

## Expected Results

After completion, you'll see:
- YAML files in `result/` directory
- Files named like: `REG_TestRun_dnn_pgd_5_*.yaml`
- Each file contains:
  - Experiment metadata
  - Classification accuracy
  - Attack success rates
  - Attack statistics
  - Timing information

## Troubleshooting

If experiment hangs or crashes:

1. **Check dataset exists**:
   ```bash
   ls -lh data/unsw_nb15.csv
   ```

2. **Try smaller dataset**:
   Create a minimal config with just 10 rows

3. **Reduce iterations**:
   ```bash
   python3 repocode.py config/test_config.yaml -c dnn -i 1
   ```

4. **Check Python version**:
   ```bash
   python3 --version
   ```

## Performance Notes

- First run is slower (model initialization)
- DNN training takes time per fold
- Full experiment with 5 folds may take 5-10 minutes
- Results are saved incrementally

## Current Status

Experiment is now running in the background. To check if it completed:
```bash
ls -lh result/
cat experiment.log  # if you ran with logging
```


