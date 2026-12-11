"""
stratified_split.py — stratifikuotas aibės paskirstymas (ML4, 2 dalis)

Ką daro:
  1. Skaito paruoštą aibę (datasets/a05.csv — 1 užduoties rezultatas).
  2. Padalija į 80 % mokymo / 20 % testavimo DALIS stratifikuotai
     (kintamas RANDOM_STATE — rezultatas nekinta tarp paleidimų).
  3. Mokymo 80 % dalį padalija į 5 stratifikuotus fold'us
     (StratifiedKFold, shuffle=True, fixed seed).
  4. Vizualizuoja:
       - kiek kiekvienos klasės objektų yra 80 % ir 20 % dalyse,
       - kiek kiekvienos klasės elementų yra kiekviename fold'e
         (ir kiek lieka validation fold'e vs train fold'ų sąjungoje).

Vizualizacijos -> visuals/split/, lentelės -> terminalas.
Tik scikit-learn + matplotlib.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# =============================================================================
# NUSTATYMAI (keisk čia)
# =============================================================================
SETTINGS = {
    "dataset_csv":   os.path.join(PROJECT_ROOT, "code/a05/a05_prepared.csv"),
    "visual_dir":    os.path.join(PROJECT_ROOT, "visuals/2"),
    "plot":          {"width": 12, "height": 5, "dpi": 150},

    "test_size":     0.20,   # 80/20 dalis
    "n_folds":       5,      # cross-validation fold'ai
    "random_state":  42,     # FIKSUOTAS — kiekvienas paleidimas identiškas
}


# =============================================================================
# Žingsniai
# =============================================================================
def load_dataset(path=None, verbose=True):
    df = pd.read_csv(path or SETTINGS["dataset_csv"])
    if verbose:
        print(f"Aibė: {len(df)} objektų, {df['class'].nunique()} klasės "
              f"({', '.join(sorted(df['class'].unique()))})")
        print("Klasės pasiskirstymas:")
        for cls, n in df["class"].value_counts().sort_index().items():
            print(f"  {cls}: {n} ({100 * n / len(df):.1f} %)")
    return df


def split_80_20(df, verbose=True):
    """Stratifikuotas 80/20 padalinimas (nekintamas dėl random_state)."""
    dev, test = train_test_split(
        df, test_size=SETTINGS["test_size"],
        stratify=df["class"], random_state=SETTINGS["random_state"])

    if verbose:
        print(f"\n80/20 padalinimas (test_size={SETTINGS['test_size']}, "
              f"random_state={SETTINGS['random_state']}):")
        print(f"  mokymo (development): {len(dev)} objektų")
        print(f"  testavimo:             {len(test)} objektų")
        print("  klasės            development        test")
        for cls in sorted(df["class"].unique()):
            n_dev = (dev["class"] == cls).sum()
            n_test = (test["class"] == cls).sum()
            print(f"    {cls}:          {n_dev:>6} ({100 * n_dev / len(dev):4.1f} %)"
                  f"   {n_test:>6} ({100 * n_test / len(test):4.1f} %)")
    return dev, test


def make_folds(dev, verbose=True):
    """80 % dalis -> 5 stratifikuoti fold'ai (fiksuotas seed)."""
    skf = StratifiedKFold(n_splits=SETTINGS["n_folds"], shuffle=True,
                          random_state=SETTINGS["random_state"])
    folds = list(skf.split(dev, dev["class"]))

    if verbose:
        print(f"\n{SETTINGS['n_folds']} stratifikuoti fold'ai "
              f"(StratifiedKFold, shuffle=True, random_state={SETTINGS['random_state']}):")
        header = "  klasė      " + "".join(
            f"fold{i + 1:>7}" for i in range(SETTINGS["n_folds"]))
        print(header)
        for cls in sorted(dev["class"].unique()):
            counts = [int((dev["class"].iloc[val].values == cls).sum())
                      for _, val in folds]
            print(f"  {cls}:     " + "".join(f"{c:>11}" for c in counts))
        sizes = [len(val) for _, val in folds]
        print(f"  dydis      " + "".join(f"{s:>11}" for s in sizes))
    return folds


# =============================================================================
# Vizualizacija
# =============================================================================
def _annotated_bars(ax, xs, values, colors, labels):
    bars = ax.bar(xs, values, color=colors, edgecolor="black", linewidth=0.6)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(v), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)


def plot_80_20(dev, test):
    classes = sorted(dev["class"].unique())
    colors = plt.cm.Set2(np.linspace(0, 1, len(classes)))

    fig, ax = plt.subplots(figsize=(SETTINGS["plot"]["width"],
                                    SETTINGS["plot"]["height"]))
    xs = np.arange(len(classes))
    dev_counts = [(dev["class"] == c).sum() for c in classes]
    test_counts = [(test["class"] == c).sum() for c in classes]

    b1 = ax.bar(xs - 0.2, dev_counts, width=0.4, color=colors,
                edgecolor="black", linewidth=0.6, label=f"mokymo 80 % (n={len(dev)})")
    b2 = ax.bar(xs + 0.2, test_counts, width=0.4, color=colors,
                edgecolor="black", linewidth=0.6, hatch="///",
                label=f"testavimo 20 % (n={len(test)})")
    # anotacija: tik objektų kiekis
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    str(int(bar.get_height())), ha="center", va="bottom",
                    fontsize=9)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{c}\n(viso {(dev['class'] == c).sum() +
                                     (test['class'] == c).sum()})"
                        for c in classes])
    ax.set_ylabel("Objektų kiekis")
    ax.set_title("Stratifikuotas 80/20 padalinimas pagal klases")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    out = os.path.join(SETTINGS["visual_dir"], "split_80_20.png")
    fig.tight_layout()
    fig.savefig(out, dpi=SETTINGS["plot"]["dpi"])
    plt.close(fig)
    print(f"Grafikas: {out}")


def plot_folds(dev, folds):
    classes = sorted(dev["class"].unique())
    colors = plt.cm.Set2(np.linspace(0, 1, len(classes)))
    n_folds = SETTINGS["n_folds"]

    fig, axes = plt.subplots(1, 2, figsize=(SETTINGS["plot"]["width"],
                                            SETTINGS["plot"]["height"]))

    # kairė: absoliutūs kiekiai fold'uose (sutapdinti stulpeliai)
    ax = axes[0]
    xs = np.arange(1, n_folds + 1)
    bottom = np.zeros(n_folds)
    for cls, color in zip(classes, colors):
        counts = np.array([(dev["class"].iloc[val].values == cls).sum()
                           for _, val in folds])
        bars = ax.bar(xs, counts, bottom=bottom, color=color,
                      edgecolor="black", linewidth=0.6, label=f"klasė {cls}")
        for x, b, c in zip(xs, bars, counts):
            ax.text(x, b.get_height() + b.get_y() - 1, str(int(c)),
                    ha="center", va="top", fontsize=8)
        bottom += counts
    for x, total in zip(xs, bottom):
        ax.text(x, total + 1, str(int(total)), ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"fold {i}" for i in xs])
    ax.set_ylabel("Objektų kiekis")
    ax.set_title(f"Klasės kiekviename fold'e (po {len(dev) // n_folds} obj.)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # dešinė: pasiskirstymo proporcijos fold'uose (%)
    ax = axes[1]
    bottom = np.zeros(n_folds)
    for cls, color in zip(classes, colors):
        counts = np.array([(dev["class"].iloc[val].values == cls).sum()
                           for _, val in folds], dtype=float)
        props = 100 * counts / np.array([len(val) for _, val in folds])
        ax.bar(xs, props, bottom=bottom, color=color, edgecolor="black",
               linewidth=0.6, label=f"klasė {cls}")
        for x, p in zip(xs, props):
            ax.text(x, bottom[xs.tolist().index(x)] + p / 2, f"{p:.1f}%",
                    ha="center", va="center", fontsize=8)
        bottom += props
    ax.set_xticks(xs)
    ax.set_xticklabels([f"fold {i}" for i in xs])
    ax.set_ylabel("Klasės dalis fold'e (%)")
    ax.set_title("Klasės proporcijos fold'uose (stratifikacija)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    out = os.path.join(SETTINGS["visual_dir"], "folds_5.png")
    fig.tight_layout()
    fig.savefig(out, dpi=SETTINGS["plot"]["dpi"])
    plt.close(fig)
    print(f"Grafikas: {out}")


# =============================================================================
# Pagrindinis įėjimo taškas
# =============================================================================
def make_stratified_split(path=None):
    os.makedirs(SETTINGS["visual_dir"], exist_ok=True)
    df = load_dataset(path)
    dev, test = split_80_20(df)
    folds = make_folds(dev)
    plot_80_20(dev, test)
    plot_folds(dev, folds)
    return dev, test, folds


if __name__ == "__main__":
    make_stratified_split()
