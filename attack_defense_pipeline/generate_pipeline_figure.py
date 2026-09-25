"""Regenerate the attack/defense pipeline figure (PNG + PDF).

Expands Defense + Evaluation to highlight the 4-panel comparison used in the
Defense for FGSM notebook (banana_split.png primary image).
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def _stage_box(ax, x, y, w, h, face, edge, title, lines, title_size=11):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        linewidth=1.8, edgecolor=edge, facecolor=face,
    ))
    ax.text(x + w / 2, y + h - 0.38, title,
            ha="center", va="center", fontsize=title_size,
            fontweight="bold", color=edge)
    ax.plot([x + 0.2, x + w - 0.2], [y + h - 0.68, y + h - 0.68],
            color=edge, lw=1.0, alpha=0.4)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 1.05 - i * 0.38, line,
                ha="center", va="center",
                fontsize=9 if i == 0 else 8.2, color="#1f2937" if i == 0 else "#4b5563")


def _mini_panel(ax, x, y, w, h, label, sublabel, face, edge):
    """Small thumbnail-style panel used in the 4-panel comparison strip."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        linewidth=1.4, edgecolor=edge, facecolor=face,
    ))
    # Fake image area
    ax.add_patch(Rectangle(
        (x + 0.12, y + 0.55), w - 0.24, h - 0.95,
        linewidth=0.8, edgecolor=edge, facecolor="white", alpha=0.85,
    ))
    ax.text(x + w / 2, y + h - 0.55, "▢", ha="center", va="center",
            fontsize=16, color=edge, alpha=0.55)
    ax.text(x + w / 2, y + 0.38, label,
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=edge)
    ax.text(x + w / 2, y + 0.14, sublabel,
            ha="center", va="center", fontsize=7, color="#64748B")


def main():
    fig, ax = plt.subplots(figsize=(15.5, 9.2), dpi=200)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 9.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Title
    ax.text(7.75, 8.75, "Adversarial Attack & Defense Pipeline",
            ha="center", va="center", fontsize=18, fontweight="bold", color="#1a2744")
    ax.text(7.75, 8.35,
            "Tricking DNNs: FGSM / HSJA / PGD  →  Defense  →  4-Panel Evaluation",
            ha="center", va="center", fontsize=10.5, color="#4a5568")

    # --- Top row: stages 1–3 (compact) ---
    top_y, top_h, top_w = 5.55, 2.15, 2.55
    stages_top = [
        (0.55, "#DBEAFE", "#1E40AF", "1. Clean Input",
         ["Original image", "MobileNetV2 / ResNet50"]),
        (4.0, "#FEE2E2", "#991B1B", "2. Attack",
         ["FGSM · HSJA · PGD", "Perturbation  ε"]),
        (7.45, "#FFEDD5", "#9A3412", "3. Adversarial",
         ["Misclassification", "Wrong label, high conf."]),
    ]
    for x, face, edge, title, lines in stages_top:
        _stage_box(ax, x, top_y, top_w, top_h, face, edge, title, lines)

    for i in range(len(stages_top) - 1):
        x1 = stages_top[i][0] + top_w + 0.05
        x2 = stages_top[i + 1][0] - 0.05
        mid_y = top_y + top_h / 2
        ax.annotate("", xy=(x2, mid_y), xytext=(x1, mid_y),
                    arrowprops=dict(arrowstyle="-|>", color="#1a2744",
                                    lw=2.0, mutation_scale=13))

    # Arrow from stage 3 down into defense/evaluation block
    ax.annotate("", xy=(11.6, 7.9), xytext=(10.0, top_y + top_h / 2),
                arrowprops=dict(arrowstyle="-|>", color="#1a2744",
                                lw=2.0, mutation_scale=13,
                                connectionstyle="arc3,rad=-0.15"))

    # --- Right / expanded: Defense (stage 4) ---
    def_x, def_y, def_w, def_h = 10.55, 5.55, 4.4, 2.15
    _stage_box(ax, def_x, def_y, def_w, def_h, "#DCFCE7", "#166534",
               "4. Defense",
               ["JPEG Compression  or  AutoEncoder",
                "Remove adversarial noise · restore label"],
               title_size=12)

    # Arrow from Defense down to Evaluation comparison
    ax.annotate("", xy=(7.75, 5.05), xytext=(12.75, 5.55),
                arrowprops=dict(arrowstyle="-|>", color="#115E59",
                                lw=2.0, mutation_scale=13,
                                connectionstyle="arc3,rad=0.2"))

    # --- Expanded Evaluation: 4-panel comparison ---
    eval_x, eval_y, eval_w, eval_h = 0.45, 1.85, 14.6, 3.05
    ax.add_patch(FancyBboxPatch(
        (eval_x, eval_y), eval_w, eval_h,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        linewidth=2.0, edgecolor="#115E59", facecolor="#F0FDFA",
    ))
    ax.text(eval_x + eval_w / 2, eval_y + eval_h - 0.35,
            "5. Evaluation — Defense Image Comparison (4-panel)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#115E59")
    ax.text(eval_x + eval_w / 2, eval_y + eval_h - 0.72,
            "Primary image:  banana_split.png   ·   Final dump-style comparison from Defense for FGSM",
            ha="center", va="center", fontsize=9, color="#334155")

    # Four panels
    panels = [
        ("Original", "banana_split.png", "#DBEAFE", "#1E40AF"),
        ("Adversarial", "after FGSM", "#FEE2E2", "#991B1B"),
        ("Defended", "JPEG / AutoEncoder", "#DCFCE7", "#166534"),
        ("Grad-CAM", "on defended image", "#CCFBF1", "#115E59"),
    ]
    panel_w, panel_h = 3.15, 1.85
    gap = 0.28
    total_panels_w = 4 * panel_w + 3 * gap
    start_x = eval_x + (eval_w - total_panels_w) / 2
    panel_y = eval_y + 0.22

    for i, (label, sub, face, edge) in enumerate(panels):
        px = start_x + i * (panel_w + gap)
        _mini_panel(ax, px, panel_y, panel_w, panel_h, label, sub, face, edge)
        if i < len(panels) - 1:
            ax.annotate("",
                        xy=(px + panel_w + gap - 0.02, panel_y + panel_h / 2),
                        xytext=(px + panel_w + 0.02, panel_y + panel_h / 2),
                        arrowprops=dict(arrowstyle="-|>", color="#64748B",
                                        lw=1.4, mutation_scale=10))

    # Panel order caption
    ax.text(eval_x + eval_w / 2, eval_y + 0.08,
            "Original  |  Adversarial  |  Defended  |  Grad-CAM",
            ha="center", va="bottom", fontsize=8.5, fontstyle="italic", color="#475569")

    # --- Bottom notes ---
    ax.add_patch(FancyBboxPatch(
        (0.45, 0.25), 14.6, 1.4,
        boxstyle="round,pad=0.03,rounding_size=0.12",
        linewidth=1.2, edgecolor="#CBD5E1", facecolor="#F8FAFC",
    ))
    ax.text(7.75, 1.35, "Images & attack scope",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#1a2744")

    notes = [
        (2.6, "Primary (defense)", "banana_split.png — 4-panel dump comparison"),
        (7.75, "Secondary demos", "lemon · orange_pen · soccer_ball · redbull"),
        (12.7, "Defense goal", "Restore correct class; Grad-CAM on defended image"),
    ]
    for x, title, desc in notes:
        ax.text(x, 0.95, title, ha="center", va="center", fontsize=9,
                fontweight="bold", color="#334155")
        ax.text(x, 0.55, desc, ha="center", va="center", fontsize=8, color="#64748B")

    plt.tight_layout(pad=0.35)
    png = os.path.join(OUT_DIR, "attack_defense_pipeline.png")
    pdf = os.path.join(OUT_DIR, "attack_defense_pipeline.pdf")
    plt.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    plt.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
