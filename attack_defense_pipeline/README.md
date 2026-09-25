# Attack & Defense Pipeline Illustration

Pipeline figure for the **Adversarial Attacks Tricking DNN** project, prepared for research presentation / paper use.

## Pipeline overview

```
Clean Input → Attack (FGSM / HSJA / PGD) → Adversarial Example → Defense → Evaluation (4-panel)
```

| Stage | What happens |
|-------|----------------|
| **1. Clean Input** | Original image is fed to a pretrained DNN (MobileNetV2 / ResNet50). |
| **2. Attack** | FGSM, HSJA, or PGD adds a small perturbation ε to cause misclassification. |
| **3. Adversarial Example** | The model predicts the wrong class, often with high confidence. |
| **4. Defense** | JPEG compression and/or AutoEncoder remove adversarial noise. |
| **5. Evaluation** | 4-panel comparison + Grad-CAM; attack/defense success rates are measured. |

This matches the notebook flow in `Defense for FGSM` (Original → FGSM → Defense → Grad-CAM), extended to also cover HSJA and PGD used elsewhere in this repository.

## Images used for defense comparison

The final dump-style **4-panel** defense comparison in the Defense for FGSM notebook uses these image states of **`banana_split.png`**:

| Panel | Image state |
|-------|-------------|
| **1. Original** | Clean `banana_split.png` |
| **2. Adversarial** | After FGSM attack |
| **3. Defended** | After JPEG compression or AutoEncoder |
| **4. Grad-CAM** | Grad-CAM heatmap on the defended image |

**Primary image:** `banana_split.png` (also present under `photo for FGSM def/` and in `Defense for FGSM.zip`).

**Secondary demo images** (used elsewhere in the repo for attack trajectories / custom demos, not the main 4-panel defense dump):

- `lemon.jpg`
- `orange_pen.png`
- `soccer_ball.png`
- `redbull.jpg`

## Files in this folder

| File | Description |
|------|-------------|
| `attack_defense_pipeline.png` | Clean academic pipeline diagram (recommended for slides/papers) |
| `attack_defense_pipeline.pdf` | Vector PDF version of the same diagram |
| `generate_pipeline_figure.py` | Script to regenerate the PNG/PDF diagrams |

## Regenerate the figure

```bash
python3 generate_pipeline_figure.py
```
