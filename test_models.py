"""Evaluate the saved pipelines without repeating training or grid search."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score, auc, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_recall_fscore_support, roc_curve,
)

from results import save_csv


def plot_curves(panels, kind, path):
    is_roc = kind == "ROC"
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5),
                             squeeze=False, layout="constrained")
    colors = ["#0072B2", "#D55E00", "#008565", "#CC79A7", "#593196"]
    for ax, (title, series) in zip(axes.flat, panels.items()):
        ax.set(title=title, xlim=(0, 1), ylim=(0, 1.01),
               xlabel="False positive rate" if is_roc else "Recall (sensitivity)",
               ylabel="True positive rate" if is_roc else "Precision")
        ax.grid(alpha=0.2)
        if is_roc:
            ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.2)
        for i, (name, pair) in enumerate(series.items()):
            x, y, area = pair[kind]
            ax.plot(x, y, color=colors[i % len(colors)], lw=1.6,
                    label=f"{name}  {area:.3f}")
        ax.legend(title=f"{kind}-AUC", loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  ncol=2, fontsize=9, frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def evaluate_models(root):
    models_dir = root / "models"
    features_test, target_test, model_names = joblib.load(models_dir / "holdout.joblib")

    test_results = []
    class_results = []
    matrices = []
    curves = {}

    for name in model_names:
        pipeline = joblib.load(models_dir / f"{name}.joblib")
        predicted = pipeline.predict(features_test)
        # The saved SVM provides decision scores instead of probabilities.
        scores = (pipeline.predict_proba(features_test) if hasattr(pipeline, "predict_proba")
                  else pipeline.decision_function(features_test))
        labels = pipeline.classes_
        matrix = pd.DataFrame(
            confusion_matrix(target_test, predicted, labels=labels),
            columns=[f"Predicted {label}" for label in labels],
        )
        matrix.insert(0, "Actual", labels)
        matrix.insert(0, "Classifier", name)
        matrices.append(matrix)
        precision, sensitivity, f1, support = precision_recall_fscore_support(
            target_test, predicted, labels=labels, average=None, zero_division=0
        )
        curves[name] = {}
        for i, label in enumerate(labels):
            positive = target_test == label
            fpr, tpr, _ = roc_curve(positive, scores[:, i])
            prec, recall, _ = precision_recall_curve(positive, scores[:, i])
            # auc integrates by trapezoids and accepts descending recall.
            roc_area = auc(fpr, tpr)
            pr_area = auc(recall, prec)
            curves[name][label] = {
                "ROC": (fpr, tpr, roc_area),
                "PR": (recall, prec, pr_area),
            }
            class_results.append({
                "Classifier": name, "Class": label, "Precision": precision[i],
                "Sensitivity": sensitivity[i], "F1": f1[i], "Objects": support[i],
                "ROC-AUC": roc_area, "PR-AUC": pr_area,
            })
        test_results.append({
            "Classifier": name,
            "Accuracy": accuracy_score(target_test, predicted),
            "Macro-F1": f1_score(target_test, predicted, average="macro"),
            "Balanced accuracy": balanced_accuracy_score(target_test, predicted)
        })

    per_class = pd.DataFrame(class_results)
    macro_auc = per_class.groupby("Classifier")[["ROC-AUC", "PR-AUC"]].mean()
    test_results = pd.DataFrame(test_results).join(macro_auc.add_prefix("Macro "), on="Classifier")

    test_results = test_results.sort_values("Macro-F1", ascending=False)
    for label, rows in per_class.groupby("Class"):
        metrics = rows.set_index("Classifier").drop(columns="Class")
        test_results = test_results.join(metrics.add_prefix(f"{label} "), on="Classifier")
    save_csv(test_results, root / "final_eval.csv")
    save_csv(pd.concat(matrices, ignore_index=True), root / "error_matrix.csv")
    plots_dir = root / "plots"
    plots_dir.mkdir(exist_ok=True)
    for kind in ("ROC", "PR"):
        by_class = {
            f"{kind}: class {label} vs. rest": {name: curves[name][label] for name in model_names}
            for label in sorted(target_test.unique())
        }
        plot_curves(by_class, kind, root / f"{kind.lower()}_curves.png")
        for name, model_curves in curves.items():
            filename = name.lower().replace(" ", "_") + f"_{kind.lower()}.png"
            plot_curves({f"{name} {kind} (one vs. rest)": model_curves}, kind, plots_dir / filename)


if __name__ == "__main__":
    evaluate_models(Path(__file__).resolve().parent)
