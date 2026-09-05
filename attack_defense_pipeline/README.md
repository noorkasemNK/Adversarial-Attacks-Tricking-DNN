# Attack & Defense Pipeline Illustration

Pipeline figure for the **Adversarial Attacks Tricking DNN** project, prepared for research presentation / paper use.

## Pipeline overview

```
Clean Input → Attack (FGSM / HSJA / PGD) → Adversarial Example → Defense → Evaluation
```

| Stage | What happens |
|-------|----------------|
| **1. Clean Input** | Original image is fed to a pretrained DNN (MobileNetV2 / ResNet50). |
| **2. Attack** | FGSM, HSJA, or PGD adds a small perturbation ε to cause misclassification. |
| **3. Adversarial Example** | The model predicts the wrong class, often with high confidence. |
| **4. Defense** | JPEG compression and/or AutoEncoder remove adversarial noise. |
| **5. Evaluation** | Grad-CAM explains attention; attack/defense success rates are measured. |

This matches the notebook flow in `Defense for FGSM` (Original → FGSM → Defense → Grad-CAM), extended to also cover HSJA and PGD used elsewhere in this repository.

## Files in this folder

| File | Description |
|------|-------------|
| `attack_defense_pipeline.png` | Clean academic pipeline diagram (recommended for slides/papers) |
| `attack_defense_pipeline.pdf` | Vector PDF version of the same diagram |
| `attack_defense_pipeline_illustration.png` | Alternate illustrated version |
| `generate_pipeline_figure.py` | Script to regenerate the PNG/PDF diagrams |

## Regenerate the figure

```bash
python3 generate_pipeline_figure.py
```
