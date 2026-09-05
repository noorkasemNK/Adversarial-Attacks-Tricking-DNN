"""Regenerate the attack/defense pipeline figure (PNG + PDF)."""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=200)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.text(7, 5.75, "Adversarial Attack & Defense Pipeline",
            ha="center", va="center", fontsize=18, fontweight="bold", color="#1a2744")
    ax.text(7, 5.35, "Tricking DNNs: FGSM / HSJA / PGD  →  Defense  →  Evaluation",
            ha="center", va="center", fontsize=10, color="#4a5568")

    stages = [
        (0.45, "#DBEAFE", "#1E40AF", "1. Clean Input",
         ["Original Image", "MobileNetV2 / ResNet50"]),
        (3.15, "#FEE2E2", "#991B1B", "2. Attack",
         ["FGSM · HSJA · PGD", "Perturbation  ε"]),
        (5.85, "#FFEDD5", "#9A3412", "3. Adversarial",
         ["Misclassification", "Wrong label, high conf."]),
        (8.55, "#DCFCE7", "#166534", "4. Defense",
         ["JPEG Compression", "or AutoEncoder"]),
        (11.25, "#CCFBF1", "#115E59", "5. Evaluation",
         ["Grad-CAM heatmap", "Attack / Defense metrics"]),
    ]

    box_w, box_h = 2.35, 2.35
    y0 = 2.15

    for x, face, edge, title, lines in stages:
        ax.add_patch(FancyBboxPatch(
            (x, y0), box_w, box_h,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            linewidth=1.8, edgecolor=edge, facecolor=face,
        ))
        ax.text(x + box_w / 2, y0 + box_h - 0.45, title,
                ha="center", va="center", fontsize=11, fontweight="bold", color=edge)
        ax.plot([x + 0.25, x + box_w - 0.25],
                [y0 + box_h - 0.78, y0 + box_h - 0.78],
                color=edge, lw=1.0, alpha=0.45)
        ax.text(x + box_w / 2, y0 + 1.05, lines[0],
                ha="center", va="center", fontsize=9.5, color="#1f2937")
        ax.text(x + box_w / 2, y0 + 0.55, lines[1],
                ha="center", va="center", fontsize=8.5, color="#4b5563")

    for i in range(len(stages) - 1):
        x1 = stages[i][0] + box_w + 0.02
        x2 = stages[i + 1][0] - 0.02
        y = y0 + box_h / 2
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="-|>", color="#1a2744",
                                    lw=2.2, mutation_scale=14))

    ax.add_patch(FancyBboxPatch(
        (0.45, 0.35), 13.15, 1.35,
        boxstyle="round,pad=0.03,rounding_size=0.12",
        linewidth=1.2, edgecolor="#CBD5E1", facecolor="#F8FAFC",
    ))
    ax.text(7, 1.35, "Pipeline Summary",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#1a2744")

    notes = [
        (1.6, "White-box", "FGSM / PGD use model gradients"),
        (6.2, "Black-box", "HSJA uses only hard labels / decisions"),
        (11.0, "Defense goal", "Restore correct class while keeping image usable"),
    ]
    for x, title, desc in notes:
        ax.text(x, 0.95, title, ha="center", va="center", fontsize=9,
                fontweight="bold", color="#334155")
        ax.text(x, 0.58, desc, ha="center", va="center", fontsize=8, color="#64748B")

    plt.tight_layout(pad=0.3)
    png = os.path.join(OUT_DIR, "attack_defense_pipeline.png")
    pdf = os.path.join(OUT_DIR, "attack_defense_pipeline.pdf")
    plt.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    plt.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
