"""Baseline classifiers and shared stratified validation folds."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocessing_b import derived_transformer, imputer
from results import save_csv


def build_pipelines():
    classifiers = {
        "kNN": (KNeighborsClassifier(), True),
        "Naive Bayes": (GaussianNB(), False),
        "Decision Tree": (DecisionTreeClassifier(random_state=42), False),
        "Random Forest": (RandomForestClassifier(random_state=42), False),
        "SVM": (SVC(), True)
    }
    pipelines = {}
    for name, (classifier, scale) in classifiers.items():
        pipelines[name] = Pipeline([
            ("imputer", clone(imputer)),
            ("derived", clone(derived_transformer)),
            ("scaler", StandardScaler() if scale else "passthrough"),
            ("classifier", classifier),
        ])
    return pipelines


def plot_baselines(baseline_results, output_path):
    fold_scores = baseline_results.set_index("Classifier").filter(regex=r"^Fold ").T
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.boxplot(
        fold_scores.to_numpy(),
        tick_labels=fold_scores.columns,
        patch_artist=True,
        boxprops={"facecolor": "#c2e6ef", "edgecolor": "#23556b"},
        medianprops={"color": "#b34212", "linewidth": 2},
        showfliers=False,
    )
    for position, scores in enumerate(fold_scores.values.T, start=1):
        ax.scatter([position] * len(scores), scores, color="#163b52", s=22, zorder=3)

    ax.set_title("Klasifikatorių Macro-F1 (5 dalių CV)")
    ax.set_ylabel("Macro-F1")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def score_fold(model, X, y):
    labels = model.classes_
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, model.predict(X), labels=labels, average=None, zero_division=0
    )
    metrics = {"macro_f1": f1.mean()}
    for label, p, r in zip(labels, precision, recall):
        metrics[f"{label} Precision"] = p
        metrics[f"{label} Recall"] = r
    return metrics


def run_cv(X_train, y_train, seed, output_path):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(cv.split(X_train, y_train))
    pipelines = build_pipelines()
    results = []

    for name, pipeline in pipelines.items():
        validation = cross_validate(pipeline, X_train, y_train, cv=folds, scoring=score_fold)
        scores = validation["test_macro_f1"]
        row = {
            "Classifier": name,
            **{f"Fold {i}": score for i, score in enumerate(scores, 1)},
            "Mean Macro-F1": scores.mean(),
            "SD": scores.std(),
        }
        for label in sorted(y_train.unique()):
            for metric in ("Precision", "Recall"):
                key = f"{label} {metric}"
                values = validation[f"test_{key}"]
                row[f"{key} Mean"] = values.mean()
                for i, value in enumerate(values, 1):
                    row[f"{key} Fold {i}"] = value
        results.append(row)

    baseline = pd.DataFrame(results).sort_values("Mean Macro-F1", ascending=False)
    save_csv(baseline, output_path.parent / "cv_scores.csv")
    plot_baselines(baseline, output_path)
    return pipelines, folds, baseline
