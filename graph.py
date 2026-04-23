import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  Style config — dark theme to match your app
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0f0c29",
    "axes.facecolor":    "#1a1a2e",
    "axes.edgecolor":    "#4a5568",
    "axes.labelcolor":   "#e0e0e0",
    "xtick.color":       "#a0aec0",
    "ytick.color":       "#a0aec0",
    "text.color":        "#e0e0e0",
    "grid.color":        "#2d3748",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "DejaVu Sans",
})

BLUE   = "#63b3ed"
RED    = "#fc8181"
GREEN  = "#68d391"
PURPLE = "#d6bcfa"
ORANGE = "#f6ad55"

# ─────────────────────────────────────────────
#  Load & prepare data
# ─────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv("creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

print("Training Logistic Regression for graphs...")
model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

y_pred       = model.predict(X_test)
y_proba      = model.predict_proba(X_test)[:, 1]

print("Generating graphs...\n")


# ═══════════════════════════════════════════════
#  GRAPH 1: CLASS DISTRIBUTION (MANDATORY)
# ═══════════════════════════════════════════════
print("📊 Graph 1: Class Distribution")

class_counts = df["Class"].value_counts().sort_index()
labels       = ["Legit (0)", "Fraud (1)"]
colors       = [BLUE, RED]

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(labels, class_counts.values, color=colors,
              width=0.45, edgecolor="#2d3748", linewidth=1.2)

# Value labels on top of bars
for bar, val in zip(bars, class_counts.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1500,
        f"{val:,}",
        ha="center", va="bottom",
        fontsize=12, fontweight="bold", color="#e0e0e0"
    )

# Percentage labels inside bars
total = class_counts.sum()
for bar, val in zip(bars, class_counts.values):
    pct = val / total * 100
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() / 2,
        f"{pct:.2f}%",
        ha="center", va="center",
        fontsize=11, color="white", fontweight="bold"
    )

ax.set_title("Class Distribution — Legit vs Fraud",
             fontsize=15, fontweight="bold", color="#63b3ed", pad=15)
ax.set_xlabel("Class", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.set_ylim(0, class_counts.max() * 1.18)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax.grid(axis="y")
ax.set_axisbelow(True)

legend_patches = [
    mpatches.Patch(color=BLUE, label=f"Legit  — {class_counts[0]:,}"),
    mpatches.Patch(color=RED,  label=f"Fraud  — {class_counts[1]:,}"),
]
ax.legend(handles=legend_patches, loc="upper right", fontsize=10,
          facecolor="#1a1a2e", edgecolor="#4a5568", labelcolor="#e0e0e0")

plt.tight_layout()
plt.savefig("graph1_class_distribution.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0c29")
plt.show()
print("   ✅ Saved: graph1_class_distribution.png\n")


# ═══════════════════════════════════════════════
#  GRAPH 2: AMOUNT DISTRIBUTION
# ═══════════════════════════════════════════════
print("📊 Graph 2: Amount Distribution")

legit_amounts = df[df["Class"] == 0]["Amount"]
fraud_amounts = df[df["Class"] == 1]["Amount"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Transaction Amount Distribution — Legit vs Fraud",
             fontsize=15, fontweight="bold", color="#63b3ed", y=1.02)

# Left: Legit histogram
axes[0].hist(legit_amounts, bins=80, color=BLUE, alpha=0.85,
             edgecolor="#0f0c29", linewidth=0.4)
axes[0].set_title("Legit Transactions", fontsize=13, color=GREEN)
axes[0].set_xlabel("Amount ($)", fontsize=11)
axes[0].set_ylabel("Count", fontsize=11)
axes[0].axvline(legit_amounts.mean(), color=ORANGE, linewidth=2,
                linestyle="--", label=f"Mean: ${legit_amounts.mean():.2f}")
axes[0].legend(facecolor="#1a1a2e", edgecolor="#4a5568",
               labelcolor="#e0e0e0", fontsize=10)
axes[0].set_xlim(0, legit_amounts.quantile(0.99))
axes[0].grid(axis="y")
axes[0].set_axisbelow(True)
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))

# Right: Fraud histogram
axes[1].hist(fraud_amounts, bins=40, color=RED, alpha=0.85,
             edgecolor="#0f0c29", linewidth=0.4)
axes[1].set_title("Fraud Transactions", fontsize=13, color=RED)
axes[1].set_xlabel("Amount ($)", fontsize=11)
axes[1].set_ylabel("Count", fontsize=11)
axes[1].axvline(fraud_amounts.mean(), color=ORANGE, linewidth=2,
                linestyle="--", label=f"Mean: ${fraud_amounts.mean():.2f}")
axes[1].legend(facecolor="#1a1a2e", edgecolor="#4a5568",
               labelcolor="#e0e0e0", fontsize=10)
axes[1].grid(axis="y")
axes[1].set_axisbelow(True)

# Stats annotation
stats_text = (
    f"Legit  avg: ${legit_amounts.mean():.2f}  |  max: ${legit_amounts.max():.2f}\n"
    f"Fraud avg: ${fraud_amounts.mean():.2f}  |  max: ${fraud_amounts.max():.2f}"
)
fig.text(0.5, -0.04, stats_text, ha="center", fontsize=10,
         color="#a0aec0", style="italic")

plt.tight_layout()
plt.savefig("graph2_amount_distribution.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0c29")
plt.show()
print("   ✅ Saved: graph2_amount_distribution.png\n")


# ═══════════════════════════════════════════════
#  GRAPH 3: ROC CURVE (VERY IMPORTANT)
# ═══════════════════════════════════════════════
print("📊 Graph 3: ROC Curve")

fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc              = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(8, 6))

# ROC curve
ax.plot(fpr, tpr, color=BLUE, linewidth=2.5,
        label=f"Logistic Regression  (AUC = {roc_auc:.4f})")

# Random classifier baseline
ax.plot([0, 1], [0, 1], color="#4a5568", linewidth=1.5,
        linestyle="--", label="Random Classifier  (AUC = 0.50)")

# Optimal threshold point (closest to top-left corner)
optimal_idx   = np.argmax(tpr - fpr)
optimal_fpr   = fpr[optimal_idx]
optimal_tpr   = tpr[optimal_idx]
optimal_thresh = thresholds[optimal_idx]

ax.scatter(optimal_fpr, optimal_tpr, color=RED, s=100, zorder=5,
           label=f"Optimal Threshold = {optimal_thresh:.3f}")
ax.annotate(
    f"  ({optimal_fpr:.3f}, {optimal_tpr:.3f})",
    xy=(optimal_fpr, optimal_tpr),
    fontsize=9, color=ORANGE,
)

# Shaded area under curve
ax.fill_between(fpr, tpr, alpha=0.08, color=BLUE)

ax.set_title("ROC Curve — Logistic Regression",
             fontsize=15, fontweight="bold", color="#63b3ed", pad=15)
ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
ax.set_ylabel("True Positive Rate (TPR / Recall)", fontsize=12)
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.grid(True)
ax.set_axisbelow(True)
ax.legend(loc="lower right", fontsize=10,
          facecolor="#1a1a2e", edgecolor="#4a5568", labelcolor="#e0e0e0")

# AUC score box
ax.text(0.60, 0.15,
        f"AUC Score: {roc_auc:.4f}",
        fontsize=13, fontweight="bold", color=GREEN,
        bbox=dict(facecolor="#1a1a2e", edgecolor=GREEN,
                  boxstyle="round,pad=0.5", alpha=0.9),
        transform=ax.transAxes)

plt.tight_layout()
plt.savefig("graph3_roc_curve.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0c29")
plt.show()
print("   ✅ Saved: graph3_roc_curve.png\n")


# ═══════════════════════════════════════════════
#  GRAPH 4: CONFUSION MATRIX
# ═══════════════════════════════════════════════
print("📊 Graph 4: Confusion Matrix")

cm     = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

fig, ax = plt.subplots(figsize=(7, 6))

# Custom color map
cmap = sns.diverging_palette(220, 20, as_cmap=True)
sns.heatmap(
    cm,
    annot=False,
    fmt="d",
    cmap="Blues",
    ax=ax,
    linewidths=2,
    linecolor="#0f0c29",
    cbar=False,
)

# Custom annotations with larger text
cell_labels = [
    [f"TN\n{tn:,}\n(True Legit)",  f"FP\n{fp:,}\n(False Alarm)"],
    [f"FN\n{fn:,}\n(Missed Fraud)", f"TP\n{tp:,}\n(Caught Fraud)"],
]
cell_colors = [
    [GREEN,  ORANGE],
    [RED,    BLUE],
]
for i in range(2):
    for j in range(2):
        ax.text(
            j + 0.5, i + 0.5,
            cell_labels[i][j],
            ha="center", va="center",
            fontsize=12, fontweight="bold",
            color=cell_colors[i][j],
        )

ax.set_title("Confusion Matrix — Logistic Regression",
             fontsize=15, fontweight="bold", color="#63b3ed", pad=15)
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label",      fontsize=12)
ax.set_xticklabels(["Legit (0)", "Fraud (1)"], fontsize=11)
ax.set_yticklabels(["Legit (0)", "Fraud (1)"], fontsize=11, rotation=0)

# Bottom stats bar
total_test   = tn + fp + fn + tp
accuracy     = (tn + tp) / total_test * 100
precision    = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
recall       = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0

stats = (f"Accuracy: {accuracy:.1f}%   |   "
         f"Precision: {precision:.1f}%   |   "
         f"Recall (Fraud): {recall:.1f}%")
fig.text(0.5, -0.03, stats, ha="center", fontsize=10,
         color="#a0aec0", style="italic")

plt.tight_layout()
plt.savefig("graph4_confusion_matrix.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0c29")
plt.show()
print("   ✅ Saved: graph4_confusion_matrix.png\n")


# ═══════════════════════════════════════════════
#  SUMMARY
# ═══════════════════════════════════════════════
print("=" * 50)
print("✅ All 4 graphs generated successfully!")
print("=" * 50)
print("Files saved in your project folder:")
print("  📁 graph1_class_distribution.png")
print("  📁 graph2_amount_distribution.png")
print("  📁 graph3_roc_curve.png")
print("  📁 graph4_confusion_matrix.png")
print()
print(f"  Model ROC-AUC : {roc_auc:.4f}")
print(f"  Accuracy      : {accuracy:.1f}%")
print(f"  Precision     : {precision:.1f}%")
print(f"  Recall(Fraud) : {recall:.1f}%")