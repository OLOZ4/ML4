"""
model_comparison.py — galutinis trijų modelių palyginimas (ML4, 5 dalis)

Ką daro:
  1. Skaito parametrus iš code/best_params.json (konfigūracijos failas —
     parametrų kode NĖRA; keisk JSON ir paleisk iš naujo).
  2. Kiekvieną algoritmą fit'ina ant visų 80 % development aibės
     (tie patys paskirstymai, random_state iš konfigo).
  3. Testuoja su 20 %: Micro-F1, Kappa, Accuracy, ROC-AUC (macro,
     one-vs-rest).
  4. Piešia VISŲ TRIJŲ ROC kreives viename grafike (macro vidurkis)
     -> visuals/5/roc_comparison.png
  5. Spausdina palyginimo lentelę + išsaugo CSV.

Paleidimas:
    python3 code/src/model_comparison.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import stratified_split as s2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# =============================================================================
# NUSTATYMAI (keisk čia)
# =============================================================================
SETTINGS = {
    # konfigūracijos failas su visų algoritmų parametrais
    "params_json":   os.path.join(PROJECT_ROOT, "code/best_params.json"),

    "visual_dir":    os.path.join(PROJECT_ROOT, "visuals/5"),
    "plot":          {"width": 8, "height": 7, "dpi": 150},
}

# algoritmo vardas JSON'e -> modelio konstruktorius (parametrai perduodami
# iš konfigo; čia tik "koks modelis", be jokių reikšmių)
ALGO_FACTORIES = {
    "tree":   lambda rs, p: make_pipeline(StandardScaler(),
                                          DecisionTreeClassifier(random_state=rs, **p)),
    "forest": lambda rs, p: make_pipeline(StandardScaler(),
                                          RandomForestClassifier(random_state=rs, **p)),
    "svm":    lambda rs, p: make_pipeline(StandardScaler(),
                                         SVC(probability=True, random_state=rs, **p)),
}


# =============================================================================
# Vienas modelis: fit ant 80 %, testas su 20 %, ROC duomenys
# =============================================================================
def evaluate_model(name, algo, params, rs, X_dev, y_dev, X_test, y_test):
    model = ALGO_FACTORIES[algo](rs, params)
    model.fit(X_dev, y_dev)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)

    classes = sorted(y_dev.unique())
    y_bin = label_binarize(y_test, classes=classes)
    # macro ROC: vidurkis per klasių AUC (one-vs-rest)
    auc_per_class = [roc_auc_score(y_bin[:, i], proba[:, i])
                     for i in range(len(classes))]
    macro_auc = float(np.mean(auc_per_class))

    return {
        "modelis": name,
        "micro_f1": f1_score(y_test, pred, average="micro"),
        "kappa": cohen_kappa_score(y_test, pred),
        "accuracy": accuracy_score(y_test, pred),
        "roc_auc_macro": macro_auc,
        "_proba": proba, "_y_bin": y_bin, "_classes": classes,
    }


# =============================================================================
# ROC kreivės visiems modeliams viename grafike (macro)
# =============================================================================
def plot_roc_comparison(results, out_png):
    fig, ax = plt.subplots(figsize=(SETTINGS["plot"]["width"],
                                    SETTINGS["plot"]["height"]))
    colors = plt.cm.Set1(np.linspace(0, 1, len(results)))

    for res, color in zip(results, colors):
        # macro ROC kreivė: vidutinis TPR/FPR per klases
        classes = res["_classes"]
        fprs, tprs = [], []
        for i in range(len(classes)):
            fpr, tpr, _ = roc_curve(res["_y_bin"][:, i], res["_proba"][:, i])
            fprs.append(fpr)
            tprs.append(tpr)
        # bendras x tinklelis, interpoliuojam TPR vidurkiui
        grid = np.linspace(0, 1, 200)
        mean_tpr = np.mean([np.interp(grid, f, t) for f, t in zip(fprs, tprs)],
                           axis=0)
        ax.plot(grid, mean_tpr, color=color, linewidth=1.8,
                label=f"{res['modelis']} (AUC = {res['roc_auc_macro']:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="atsitiktinis")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC kreivių palyginimas (macro, testavimo 20 %)")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=SETTINGS["plot"]["dpi"])
    plt.close(fig)
    print(f"Grafikas: {out_png}")


# =============================================================================
# Pagrindinė eiga
# =============================================================================
def run_comparison():
    with open(SETTINGS["params_json"], encoding="utf-8") as f:
        config = json.load(f)
    rs = config["random_state"]
    print(f"Parametrai iš {SETTINGS['params_json']} (random_state={rs})\n")

    # tie patys paskirstymai kaip visur (random_state iš konfigo atitinka 42)
    df = s2.load_dataset()
    if rs != s2.SETTINGS["random_state"]:
        print(f"ĮSPĖJIMAS: random_state ({rs}) skiriasi nuo 2 dalies "
              f"({s2.SETTINGS['random_state']}) — paskirstymai nesutaps!")
    dev, test = s2.split_80_20(df)
    X_dev, y_dev = dev.drop(columns="class"), dev["class"]
    X_test, y_test = test.drop(columns="class"), test["class"]

    results = []
    for name, cfg in config["classifiers"].items():
        print(f"Vertinamas: {name} ({cfg['algorithm']}) — {cfg['params']}")
        results.append(evaluate_model(name, cfg["algorithm"], cfg["params"],
                                      rs, X_dev, y_dev, X_test, y_test))

    # lentelė
    tbl = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                        for r in results])
    print("\nGalutinis palyginimas (fit ant 80 %, testas su 20 %):")
    print(f"  {'modelis':<18}{'Micro-F1':<12}{'Kappa':<12}"
          f"{'Accuracy':<12}{'ROC-AUC':<12}")
    for _, r in tbl.iterrows():
        print(f"  {r['modelis']:<18}{r['micro_f1']:<12.4f}{r['kappa']:<12.4f}"
              f"{r['accuracy']:<12.4f}{r['roc_auc_macro']:<12.4f}")

    os.makedirs(SETTINGS["visual_dir"], exist_ok=True)
    out_csv = os.path.join(SETTINGS["visual_dir"], "final_comparison.csv")
    tbl.to_csv(out_csv, index=False)
    print(f"\nLentelė: {out_csv}")

    plot_roc_comparison(results, os.path.join(SETTINGS["visual_dir"],
                                              "roc_comparison.png"))
    return tbl


if __name__ == "__main__":
    run_comparison()
