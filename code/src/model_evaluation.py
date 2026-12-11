"""
model_evaluation.py — 5 klasifikatoriai su stratifikuotu CV (ML4, 3 dalis)

Ką daro:
  1. Naudoja anksčiau sudarytą stratifikuotą paskirstymą (stratified_split):
     80 % development aibė + tie patys 5 fold'ai (fiksuotas seed).
  2. Kiekvienam iš 5 klasifikatorių paleidžia 5-fold CV:
       - kiekvieno foldo viduje: StandardScaler fit'inamas TIK ant
         mokymo 4/5 dalies (jokio nutekėjimo iš validation),
       - matuojami Micro-F1 ir Balanced Accuracy (vidutinis recall
         per tris klases) kiekvienam fold'ui atskirai.
  3. Vizualizuoja boxplot: kiekvienam klasifikatoriui 5 foldų reikšmės
     (vidurkis + sklaida) abiem rodikliams -> visuals/3/.
  4. Spausdina lentelę: mean ± SD kiekvienam klasifikatoriui.

Tik scikit-learn.
"""

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import stratified_split as s2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# =============================================================================
# NUSTATYMAI (keisk čia)
# =============================================================================
SETTINGS = {
    "visual_dir":    os.path.join(PROJECT_ROOT, "visuals/3"),
    "plot":          {"width": 12, "height": 5, "dpi": 150},
    "random_state":  42,

    # 5 klasifikatoriai (numatytieji hiperparametrai; optimizuojami 4 dalyje)
    # VISI su z-skaliavimu foldo viduje (Pipeline = scaler fit'inamas tik
    # ant 4/5 mokymo dalies); medžiams skaliavimas nekenkia, o Pipeline
    # užtikrina vienodą apdorojimą visiems algoritmams
    "classifiers": {
        "Naive Bayes": lambda rs: make_pipeline(
            StandardScaler(), GaussianNB()),
        "KNN": lambda rs: make_pipeline(
            StandardScaler(), KNeighborsClassifier()),
        "Decision Tree": lambda rs: make_pipeline(
            StandardScaler(), DecisionTreeClassifier(random_state=rs)),
        "Random Forest": lambda rs: make_pipeline(
            StandardScaler(), RandomForestClassifier(
                n_estimators=100, random_state=rs)),
        "SVM (RBF)": lambda rs: make_pipeline(
            StandardScaler(), SVC(random_state=rs)),
    },
}


# =============================================================================
# CV įvertinimas
# =============================================================================
def evaluate_classifiers(dev, folds):
    """Grąžina DataFrame: klasifikatorius x foldas -> micro_f1, balanced_acc."""
    X = dev.drop(columns="class")
    y = dev["class"]
    rows = []

    for name, make in SETTINGS["classifiers"].items():
        t0 = time.perf_counter()
        for fold_no, (train_idx, val_idx) in enumerate(folds, start=1):
            model = make(SETTINGS["random_state"])
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = model.predict(X.iloc[val_idx])

            # micro-F1 (pagrindinis), kappa (antrinis: sutapimas virš
            # atsitiktinio), balanced accuracy (papildomas, CSV)
            rows.append({
                "classifier": name, "fold": fold_no,
                "micro_f1": f1_score(y.iloc[val_idx], pred, average="micro"),
                "kappa": cohen_kappa_score(y.iloc[val_idx], pred),
                "balanced_acc": balanced_accuracy_score(y.iloc[val_idx], pred),
            })
        dt = time.perf_counter() - t0
        print(f"  {name:<20} paruošta ({dt:.1f} s)")

    return pd.DataFrame(rows)


# =============================================================================
# Vizualizacija: boxplot abiem rodikliams
# =============================================================================
def plot_boxplots(results):
    metrics = [("micro_f1", "Micro-F1"),
               ("kappa", "Cohen's Kappa")]
    fig, axes = plt.subplots(1, 2, figsize=(SETTINGS["plot"]["width"],
                                             SETTINGS["plot"]["height"]))

    for ax, (col, title) in zip(axes, metrics):
        data = [results.loc[results["classifier"] == c, col].values
                for c in results["classifier"].unique()]
        bp = ax.boxplot(data, patch_artist=True, showmeans=True,
                        meanprops={"marker": "D", "markerfacecolor": "red",
                                   "markeredgecolor": "red", "markersize": 6})
        for patch in bp["boxes"]:
            patch.set_facecolor("#a8d5e2")
            patch.set_edgecolor("black")
        for med in bp["medians"]:
            med.set_color("#A23B72")
            med.set_linewidth(2)
        ax.set_xticklabels(results["classifier"].unique(), rotation=20,
                           ha="right", fontsize=9)
        ax.set_ylabel(title)
        ax.set_title(f"{title} per 5 CV fold'us (deimantas = vidurkis)")
        ax.grid(axis="y", alpha=0.3)

    out = os.path.join(SETTINGS["visual_dir"], "cv_boxplots.png")
    fig.tight_layout()
    fig.savefig(out, dpi=SETTINGS["plot"]["dpi"])
    plt.close(fig)
    print(f"Grafikas: {out}")


# =============================================================================
# Lentelė: mean ± SD
# =============================================================================
def summary_table(results):
    tbl = (results.groupby("classifier")
           .agg(micro_f1_mean=("micro_f1", "mean"),
                micro_f1_sd=("micro_f1", "std"),
                kappa_mean=("kappa", "mean"),
                kappa_sd=("kappa", "std"))
           .sort_values("micro_f1_mean", ascending=False))
    print("\nCV rezultatų lentelė (mean ± SD per 5 fold'us):")
    print(f"  {'klasifikatorius':<22}{'Micro-F1':<20}{'Kappa':<20}")
    for name, row in tbl.iterrows():
        print(f"  {name:<22}"
              f"{row.micro_f1_mean:.4f} ± {row.micro_f1_sd:.4f}   "
              f"{row.kappa_mean:.4f} ± {row.kappa_sd:.4f}")
    return tbl


# =============================================================================
# Pagrindinis įėjimo taškas
# =============================================================================
def run_model_evaluation():
    os.makedirs(SETTINGS["visual_dir"], exist_ok=True)

    # tie patys paskirstymai kaip 2 dalyje (fiksuotas seed)
    df = s2.load_dataset()
    dev, test = s2.split_80_20(df)
    folds = s2.make_folds(dev)

    print("\nCV įvertinimas (5 klasifikatoriai x 5 fold'ai):")
    results = evaluate_classifiers(dev, folds)

    plot_boxplots(results)
    tbl = summary_table(results)

    out_csv = os.path.join(SETTINGS["visual_dir"], "cv_results.csv")
    results.to_csv(out_csv, index=False)
    print(f"Detalūs rezultatai: {out_csv}")
    return results, tbl


if __name__ == "__main__":
    run_model_evaluation()
