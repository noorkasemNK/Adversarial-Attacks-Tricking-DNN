# Adversarial Attacks with Constraint Guaranteed Evasion (CGE)

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A comprehensive framework for generating **constrained adversarial examples** on tabular data using multiple attack methods with **Constraint Guaranteed Evasion (CGE)** validation.

## 🎯 Overview

This repository implements **augmented tabular adversarial evasion attacks** that guarantee generated adversarial examples satisfy domain constraints. Unlike standard adversarial attacks that may produce invalid examples, this framework ensures all adversarial samples are both **effective** (fool the model) and **valid** (satisfy domain rules).

### Key Innovation: CGE (Constraint Guaranteed Evasion)

**CGE** is a post-processing validation algorithm that:
- ✅ **Guarantees** all adversarial examples satisfy domain constraints
- ✅ Works with **any** attack method (PGD, ZOO, HopSkipJump)
- ✅ Maintains high evasion rates while ensuring 100% validity
- ✅ More efficient than building constraints into attacks

## 🚀 Features

### Supported Attack Methods

1. **Projected Gradient Descent (PGD)** - Iterative gradient-based attack
   - Standard PGD (unconstrained)
   - **VPGD** (PGD + CGE validation)
   - **CPGD** (Constrained PGD - comparison baseline)

2. **HopSkipJump (HSJ)** - Decision-based black-box attack
   - Standard HopSkipJump
   - **VHSJ** (HopSkipJump + CGE validation)
   - Query-efficient, works on any classifier

3. **Zeroth-Order Optimization (ZOO)** - Gradient-free attack
   - Standard ZOO
   - **VZoo** (ZOO + CGE validation)

4. **Fast Gradient Sign Method (FGSM)** - Single-step attack
   - Included for educational purposes

### Supported Classifiers

- **Deep Neural Networks (DNN)** - Keras/TensorFlow
- **XGBoost** - Gradient boosting ensemble

### Supported Datasets

- **IoT-23** - Malicious and benign IoT network traffic (10,000 samples)
- **UNSW-NB15** - Network intrusion detection (10,000 samples)
- **URL** - Legitimate and phishing URLs (11,430 samples)
- **LCLD** - Lending Club loan data (20,000 samples)

### How Datasets Work with Each Attack

**FGSM** uses a single image rather than a tabular dataset. In the `first gradient attack` notebook, the code fetches one image via `tf.keras.utils.get_file('YellowLabradorLooking_new.jpg', 'https://storage.googleapis.com/download.tensorflow.org/example_images/...')`, decodes it with `tf.image.decode_image`, and preprocesses it for MobileNetV2 (resize to 224×224, normalize to the model’s expected range). That single preprocessed image is passed to the model and to `create_adversarial_pattern`, which computes the gradient of the loss with respect to the input and applies the FGSM step. So FGSM in this project runs on **one ImageNet-style image** with a **pretrained MobileNetV2** classifier, for demonstration only; it is separate from the tabular experiment pipeline.

**HSJA (HopSkipJump)** is used in two ways. In **hsja_repo**, it runs on **image data**: the `ImageData` class in `load_data.py` loads CIFAR-10, CIFAR-100, or MNIST from `keras.datasets` (e.g. `cifar10.load_data()`), normalizes pixels to [0, 1], one-hot encodes labels, and exposes `x_val` and `y_val`. Scripts like `main.py` and `run_figure7.py` call `construct_model_and_data(args)`, which instantiates `ImageData(args.dataset_name)`, takes `x_test, y_test = dataset.x_val, dataset.y_val`, and uses `split_data()` to form train/test (and, for targeted attacks, target images per class). Those image arrays are then passed to `hsja()` along with a pre-trained ResNet (or CNN/DenseNet) and clip bounds; the attack treats each sample as an image tensor. In the **main experiment framework** (e.g. `repocode.py` and `exp/`), **VHSJ** runs on the **same tabular datasets as PGD**: data is loaded via the experiment’s `read_dataset` and KFold pipeline, so the classifier receives tabular feature vectors and HSJ operates on those rows.

**PGD** (and VPGD/CPGD) use **tabular CSV datasets** only. The dataset path is set in the YAML config (e.g. `dataset: data/unsw_nb15.csv` in `config/test_config.yaml`). In `exp/experiment.py`, `prepare_input_data()` calls `read_dataset(self.config.dataset)` from `exp/utility.py`, which does `pd.read_csv(dataset_path).fillna(0)` and returns column names and a numeric array. The code then normalizes each feature to [0, 1] using per-column min/max, builds `attr_range` for constraints, drops rows that violate constraints via `score_valid`, and builds KFold splits. The attack runner sets `self.ori_x = cls.test_x` (the tabular test matrix) and passes it to the ART PGD (or VPGD) wrapper; the attack thus receives **feature matrices** of shape `(n_samples, n_features)` for datasets like UNSW-NB15, IoT-23, URL, and LCLD, with DNN or XGBoost as the classifier. So in this codebase, PGD is fully integrated with the tabular data pipeline and constraint validation, while FGSM is image-based in a notebook and HSJA appears both as an image attack in hsja_repo and as a tabular attack (VHSJ) in the main experiments.

## 📋 Requirements

- Python 3.9 or higher
- GNU make 3.81 or later
- 4GB+ RAM recommended

## 🔧 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/noorkasemNK/adversarial-attacks.git
cd adversarial-attacks
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 📖 Quick Start

### Basic Example

Run a simple test experiment:

```bash
python3 repocode.py config/test_config.yaml
```

### Run with Constraint Validation

```bash
python3 repocode.py config/prf1_1.yaml -c dnn -a pgd -v
```

### Command Line Options

```bash
python3 repocode.py <config_file> [OPTIONS]

Options:
  -v, --validate          Enable CGE constraint validation
  -a, --attack ATTACK     Attack method: pgd, zoo, hsj, cpgd
  -c, --cls CLASSIFIER    Classifier: dnn, xgb
  -i ITERATIONS           Max attack iterations (0-500)
  --reset_all             Reset all features for invalid records
  -o, --out DIR           Output directory for results
  --fn PATTERN            Custom filename pattern
```

## 📊 How It Works

### Attack Workflow

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐ 
│   Input      │────▶│   Attack     │────▶│   CGE        │────▶│   Valid      │
│   Data       │     │   (PGD/ZOO/ │     │   Validation │     │   Adversarial│
│              │     │    HSJ)     │     │              │     │   Example    │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
```

1. **Attack Generation**: Standard attack (PGD/ZOO/HSJ) generates adversarial example
2. **CGE Validation**: Constraint validation checks domain rules
3. **Constraint Enforcement**: Invalid features reset to original values
4. **Result**: Valid adversarial example that fools the model

### Example: PGD with CGE

```python
# From exp/pgd.py
class VPGD(ProjectedGradientDescent, Validatable):
    def _compute(self, ...):
        # Step 1: Run standard PGD attack
        x_adv = super()._compute(...)
        
        # Step 2: Enforce constraints via CGE
        return self.cge.enforce(x, x_adv)
```

## 📈 Results

### Performance Comparison

**Evasion Success Rates (with constraints enabled):**

| Dataset | VPGD | CPGD | VHSJ | VZoo |
|---------|------|------|------|------|
| IoT-23 | **50.1%** (100% valid) | 50.2% (0% valid) | 0.0% | 3.0% |
| LCLD | **64.0%** (100% valid) | 38.8% (0% valid) | 20.6% | 26.8% |
| UNSW-NB15 | **91.4%** (100% valid) | 70.2% (36.2% valid) | 52.6% | 86.2% |
| URL | **95.3%** (100% valid) | 53.7% (22.8% valid) | 42.5% | 89.6% |

**Key Finding**: VPGD (PGD + CGE) achieves high evasion rates while maintaining **100% constraint satisfaction**, outperforming CPGD which often produces invalid examples.

### Constraint Performance

As constraints increase, CGE-augmented attacks maintain validity:

| Constraints | PGD (unconstrained) | VPGD (CGE) | CPGD |
|-------------|---------------------|------------|------|
| 3 constraints | 80.4% valid | **91.5% valid** | 36.4% valid |
| 12 constraints | 67.9% valid | **91.7% valid** | 1.9% valid |

## 📁 Repository Structure

```
.
├── exp/                    # Core experiment modules
│   ├── attack.py          # Attack runner and selection
│   ├── pgd.py             # PGD implementation (VPGD)
│   ├── hopskip.py         # HopSkipJump (VHSJ)
│   ├── zoo.py             # ZOO (VZoo)
│   ├── cpgd.py            # Constrained PGD (baseline)
│   ├── classifier.py      # Classifier implementations
│   └── experiment.py      # Main experiment class
├── cge/                    # CGE framework
│   ├── validation.py      # Constraint validation algorithm
│   └── types.py           # Type definitions
├── comparison/            # Comparison implementations
│   └── cpgd/              # CPGD baseline attack
├── config/                 # Experiment configurations
│   ├── default.yaml       # Default settings
│   ├── iot23.yaml         # IoT-23 dataset config
│   ├── unsw.yaml          # UNSW-NB15 config
│   └── prf*.yaml          # Performance test configs
├── data/                   # Datasets
│   ├── unsw_nb15.csv
│   ├── iot23.csv
│   └── ...
├── hsja_repo/             # HopSkipJump repository
│   └── trajectories/      # Attack trajectory visualizations
├── result/                 # Experiment results
│   └── plots/             # Generated visualizations
└── requirements.txt       # Python dependencies
```

## 🔬 Understanding the Attacks

### Projected Gradient Descent (PGD)

**What it is**: Iterative gradient-based attack that projects perturbations onto an Lp-ball.

**How it works**:
1. Compute gradient of loss w.r.t. input
2. Take step in gradient direction
3. Project onto epsilon-ball
4. Clip to valid data range
5. Repeat for `max_iter` iterations

**Configuration**:
```yaml
pgd:
  norm: "inf"          # L∞ norm
  eps: 0.4             # Maximum perturbation
  eps_step: 0.1        # Step size per iteration
  max_iter: 40         # Number of iterations
  num_random_init: 40  # Random restarts
```

**Impact on Results**:
- High evasion rates (90%+ on most datasets)
- With CGE: 100% constraint satisfaction
- Efficient execution (~1.4x overhead with CGE)

### HopSkipJump (HSJ)

**What it is**: Decision-based black-box attack that only requires class predictions.

**How it works**:
1. Initialize adversarial example
2. Estimate gradient using binary search
3. Move toward decision boundary
4. Project onto constraint set
5. Repeat until misclassification

**Why it matters**:
- Works on any classifier (no gradients needed)
- Practical for real-world scenarios
- Query-efficient compared to other black-box methods

**Impact on Results**:
- Moderate evasion rates (20-60% depending on dataset)
- With CGE: All examples are valid
- Slower than PGD but more realistic

## 🎓 Key Concepts

### Constraint Guaranteed Evasion (CGE)

CGE is a **post-processing validation layer** that:

1. **Validates** generated adversarial examples against domain constraints
2. **Resets** invalid features to original values
3. **Guarantees** 100% constraint satisfaction

**Example Constraint** (from IoT-23 dataset):
```python
# If connection not established, bytes must be 0
constraint: state_INT != 1 or dbytes == 0
```

### Why Constraints Matter

In tabular data, adversarial examples must satisfy:
- **Network traffic**: Protocol/port relationships, connection states
- **Financial data**: Income/loan amount relationships
- **URLs**: Protocol/domain validity

Without constraints, attacks may produce:
- ❌ Invalid network packets
- ❌ Impossible financial records
- ❌ Malformed URLs

With CGE:
- ✅ All examples are domain-valid
- ✅ Realistic security evaluation
- ✅ Practical attack scenarios

## 📊 Visualizations

Generate plots from results:

```bash
# Generate bar charts and tables
make plots

# Plot from specific directory
make plots DIR=result
```

Results include:
- Evasion success rates
- Constraint satisfaction rates
- Performance comparisons
- Execution time analysis

## 🔍 Example: Running an Experiment

### Step 1: Configure Experiment

Edit `config/test_config.yaml`:
```yaml
dataset: data/unsw_nb15.csv
attack: pgd
classifier: dnn
constraints:
  # Define your constraints here
```

### Step 2: Run Experiment

```bash
python3 repocode.py config/test_config.yaml -v -a pgd -c dnn
```

### Step 3: View Results

Results are saved in `result/` directory:
- YAML files with detailed metrics
- Plots in `result/plots/`
- Classification analysis

## 📚 References

### Papers

- **CGE Framework**: Constraint Guaranteed Evasion attacks
- **PGD**: [Madry et al. (2017)](https://arxiv.org/abs/1706.06083) - Towards Deep Learning Models Resistant to Adversarial Attacks
- **HopSkipJump**: [Chen et al. (2019)](https://arxiv.org/abs/1904.02144) - HopSkipJumpAttack: A Query-Efficient Decision-Based Adversarial Attack
- **CPGD**: [Simonetto et al. (2021)](https://arxiv.org/abs/2112.01156) - Constrained Projected Gradient Descent

### Datasets

- **IoT-23**: [Zenodo](https://doi.org/10.5281/zenodo.4743746)
- **UNSW-NB15**: [IEEE MilCIS 2015](https://doi.org/10.1109/MilCIS.2015.7348942)
- **URL**: [Engineering Applications of AI](https://doi.org/10.1016/j.engappai.2021.104347)
- **LCLD**: [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Based on the [CGE framework](https://github.com/aucad/cge)
- Uses [Adversarial Robustness Toolbox (ART)](https://github.com/Trusted-AI/adversarial-robustness-toolbox)
- HopSkipJump implementation from original authors

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Note**: This framework is designed for research purposes. Use responsibly and in accordance with applicable laws and ethical guidelines.
