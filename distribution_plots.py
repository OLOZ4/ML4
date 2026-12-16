"""Class counts for the held-out split and the actual CV validation folds."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_distributions(y_train, y_test, folds, output_dir):
    output_dir.mkdir(exist_ok=True)
    labels = sorted(set(y_train) | set(y_test))
    colors = ["#174766", "#087569", "#a64620", "#705497", "#ba861e"]

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    positions = np.arange(len(labels))
    for values, name, offset, color in [
        (y_train, "Mokymo imtis", -0.18, colors[0]),
        (y_test, "Testavimo imtis", 0.18, colors[2]),
    ]:
        counts = values.value_counts().reindex(labels, fill_value=0)
        share = len(values) / (len(y_train) + len(y_test))
        bars = ax.bar(positions + offset, counts, width=0.36, color=color,
                      label=f"{name} ({share * 100:.0f} %, n = {len(values)})")
        ax.bar_label(bars, padding=4)
    ax.set_xticks(positions, [f"{label} klasė" for label in labels])
    ax.set_ylabel("Objektų skaičius")
    ax.set_title("Objektų skaičius mokymo ir testavimo imtyse", weight="bold", pad=12)
    ax.margins(y=0.25)
    ax.legend(loc="upper center", ncol=2, frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / "train_test_counts.png", dpi=180)
    plt.close(fig)

    counts = pd.DataFrame([
        y_train.iloc[validation].value_counts().reindex(labels, fill_value=0)
        for _, validation in folds
    ])
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    positions = np.arange(len(folds))
    totals = counts.sum(axis=1).to_numpy()
    bottom = np.zeros(len(folds))
    for i, label in enumerate(labels):
        sizes = counts[label].to_numpy()
        bars = ax.bar(positions, sizes, bottom=bottom, width=0.76,
                      color=colors[i % len(colors)], label=f"{label} klasė")
        text = [f"{n} ({100 * n / total:.1f} %)".replace(".", ",")
                for n, total in zip(sizes, totals)]
        ax.bar_label(bars, labels=text, label_type="center", color="white", weight="bold")
        bottom += sizes
    for x, total in zip(positions, totals):
        ax.annotate(f"{total} ({100 * total / len(y_train):.0f} %)", (x, total),
                    xytext=(0, 5), textcoords="offset points", ha="center", weight="bold")
    ax.set_xticks(positions, [f"{i + 1} dalis" for i in positions])
    ax.set_ylabel("Objektų skaičius")
    ax.set_title("Objektų skaičius pagal klasę ir kryžminės validacijos dalį",
                 weight="bold", pad=12)
    ax.margins(y=0.20)
    ax.legend(loc="upper center", ncol=len(labels), frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / "fold_counts.png", dpi=180)
    plt.close(fig)
