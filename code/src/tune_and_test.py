"""
tune_and_test.py — 3 geriausiu algoritmų individually tyrimas (ML4, 4 dalis)

Ką daro (kiekvienam algoritmui atskirai, su JŪSŲ nurodytais parametrais):
  1. Naudoja tą patį stratifikuotą 80/20 paskirstymą ir tuos pačius
     5 fold'us kaip 2-3 dalys (random_state=42).
  2. GridSearchCV ant tų pačių 5 fold'ų -> geriausi parametrai
     (grid'ą keisk SETTINGS[classifiers][...]["grid"]).
  3. Įvertina CV rezultatus (Micro-F1 + Kappa mean ± SD per fold'us).
  4. Tunina galutini modelį ant VISŲ 80 % ir testuoja su 20 %.
  5. Piešia ROC kreives (one-vs-rest, macro vidurkis) + confusion matrix.

Paleidimas atskirai (SVARBU - kiekvienas algoritmas individualiai):
    python3 code/src/tune_and_test.py tree
    python3 code/src/tune_and_test.py forest
    python3 code/src/tune_and_test.py svm
    python3 code/src/tune_and_test.py all
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

import stratified_split as s2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# =============================================================================
# NUSTATYMAI (keisk čia) — grid'ai = parametru paieškos erdvės
# =============================================================================
SETTINGS = {
    "visual_dir":    os.path.join(PROJECT_ROOT, "visuals/4"),
    "plot":          {"width": 6, "height": 5, "dpi": 150},
    "random_state":  42,

    "classifiers": {
        "tree": {
            "name": "Decision Tree",
            # priešdėlis "decisiontreeclassifier__" — Pipeline žingsnio vardas
            "grid": {
                "decisiontreeclassifier__max_depth":        [3, 5, 7, 10, None],
                "decisiontreeclassifier__min_samples_split": [2, 5, 10],
                "decisiontreeclassifier__min_samples_leaf":  [1, 2, 5],
                "decisiontreeclassifier__criterion":        ["gini", "entropy"],
            },
        },
        "forest": {
            "name": "Random Forest",
            "grid": {
                "randomforestclassifier__n_estimators":  [100, 200],
                "randomforestclassifier__max_depth":     [None, 10, 20],
                "randomforestclassifier__min_samples_leaf": [1, 2, 5],
                "randomforestclassifier__max_features":  ["sqrt", "log2"],
            },
        },
        "svm": {
            "name": "SVM (RBF)",
            "grid": {
                "svc__C":     [0.1, 1, 10, 100],
                "svc__gamma": ["scale", 0.01, 0.1],
                "svc__kernel": ["rbf"],
            },
        },
    },
}


# =============================================================================
# Modelio ir požymių paruošimas
# =============================================================================
def make_model(key, params):
    """Pipeline pagal algoritmą; params gali turėti pipeline priešdėlius
    (pvz. 'decisiontreeclassifier__max_depth') arba būti 'švarūs'."""
    rs = SETTINGS["random_state"]
    clean = {k.replace("decisiontreeclassifier__", "")
              .replace("randomforestclassifier__", "")
              .replace("svc__", ""): v for k, v in params.items()}
    if key == "tree":
        from sklearn.tree import DecisionTreeClassifier
        return make_pipeline(StandardScaler(),
                             DecisionTreeClassifier(random_state=rs, **clean))
    if key == "forest":
        from sklearn.ensemble import RandomForestClassifier
        return make_pipeline(StandardScaler(),
                             RandomForestClassifier(random_state=rs, **clean))
    if key == "svm":
        from sklearn.svm import SVC
        return make_pipeline(StandardScaler(),
                             SVC(probability=True, random_state=rs, **clean))
    raise KeyError(key)


# =============================================================================
# Pagrindinė eiga vienam algoritmui
# =============================================================================
def tune_and_test(key):
    cfg = SETTINGS["classifiers"][key]
    print(f"=== {cfg['name']} ({key}) ===\n")

    # tie patys paskirstymai ir fold'ai kaip 2-3 dalyse (bevedysena)
    df = s2.load_dataset(verbose=False)
    dev, test = s2.split_80_20(df, verbose=False)
    folds = s2.make_folds(dev, verbose=False)
    X_dev, y_dev = dev.drop(columns="class"), dev["class"]
    X_test, y_test = test.drop(columns="class"), test["class"]
    classes = sorted(y_dev.unique())

    # --- 1. hiperparametru paieška (GridSearchCV, tie patys fold'ai) ---
    # kiekviena kombinacija: parametrai + CV Micro-F1 + Kappa
    model_for_grid = make_model(key, {})
    grid = GridSearchCV(model_for_grid, cfg["grid"], cv=folds,
                        scoring="f1_micro", n_jobs=-1, return_train_score=False)
    grid.fit(X_dev, y_dev)

    print("Parametru kombinacijos (CV Micro-F1 / Kappa):")
    cv_results = grid.cv_results_
    for params, mean_f1 in zip(cv_results["params"], cv_results["mean_test_score"]):
        print(f"  {params}  ->  F1 = {mean_f1:.4f}")
    best = grid.best_params_
    print(f"\nGeriausia kombinacija: {best}")
    print(f"  CV Micro-F1: {grid.best_score_:.4f}")

    # Kappa geriausiai kombinacijai (atskira CV eiga)
    cv_rows = []
    for fold_no, (tr, va) in enumerate(folds, start=1):
        m = make_model(key, best)
        m.fit(X_dev.iloc[tr], y_dev.iloc[tr])
        pred = m.predict(X_dev.iloc[va])
        cv_rows.append({"fold": fold_no,
                        "micro_f1": f1_score(y_dev.iloc[va], pred,
                                             average="micro"),
                        "kappa": cohen_kappa_score(y_dev.iloc[va], pred)})
    cv_df = pd.DataFrame(cv_rows)
    print(f"  CV Kappa:    {cv_df.kappa.mean():.4f} ± {cv_df.kappa.std():.4f}\n")

    # --- 2. galutinis modelis: fit ant visu 80 %, testas su 20 % ---
    final = make_model(key, best)
    final.fit(X_dev, y_dev)
    pred_test = final.predict(X_test)

    test_f1 = f1_score(y_test, pred_test, average="micro")
    test_kappa = cohen_kappa_score(y_test, pred_test)
    print(f"TESTAS (fit ant visu 80 %, testuota su 20 %):")
    print(f"  Micro-F1: {test_f1:.4f}   Kappa: {test_kappa:.4f}\n")

    # --- 3. ROC kreive (one-vs-rest, macro vidurkis) ---
    plot_roc(final, X_test, y_test, classes, cfg["name"], key)

    return {"key": key, "name": cfg["name"], "best_params": best,
            "cv_f1_mean": cv_df.micro_f1.mean(), "cv_f1_sd": cv_df.micro_f1.std(),
            "cv_kappa_mean": cv_df.kappa.mean(), "cv_kappa_sd": cv_df.kappa.std(),
            "test_f1": test_f1, "test_kappa": test_kappa}


def plot_roc(model, X_test, y_test, classes, name, key):
    """ROC one-vs-rest kiekvienai klasei + macro vidurkis."""
    y_bin = label_binarize(y_test, classes=classes)
    y_score = model.predict_proba(X_test)

    fig, ax = plt.subplots(figsize=(SETTINGS["plot"]["width"],
                                    SETTINGS["plot"]["height"]))
    aucs = {}
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        aucs[cls] = roc_auc_score(y_bin[:, i], y_score[:, i])
        ax.plot(fpr, tpr, linewidth=1.6,
                label=f"klasė {cls} (AUC = {aucs[cls]:.3f})")
    macro_auc = np.mean(list(aucs.values()))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="atsitiktinis")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{name} — ROC (testavimo 20 %, macro AUC = {macro_auc:.3f})")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    os.makedirs(SETTINGS["visual_dir"], exist_ok=True)
    out = os.path.join(SETTINGS["visual_dir"], f"roc_{key}.png")
    fig.tight_layout()
    fig.savefig(out, dpi=SETTINGS["plot"]["dpi"])
    plt.close(fig)
    print(f"Grafikas: {out}\n")
    return aucs


# =============================================================================
# Įėjimo taškas
# =============================================================================
def run(key):
    if key == "all":
        results = [run(k) for k in ["tree", "forest", "svm"]]
        return results
    return [tune_and_test(key)]


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg not in ("tree", "forest", "svm", "all"):
        sys.exit(f"Naudojimas: python3 {sys.argv[0]} [tree|forest|svm|all]")
    run(arg)
