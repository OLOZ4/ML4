"""Tune classifiers on the baseline folds and save the refitted pipelines."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

from results import save_csv


PARAM_GRIDS = {
    "kNN": {
        "classifier__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
        "classifier__weights": ["uniform", "distance"],
        "classifier__p": [1, 2]
    },

    "Naive Bayes": {
        "classifier__var_smoothing": np.logspace(-12, -1, 12)
    },

    "Decision Tree": {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 5, 10, 15, 20, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4, 8]
    },

    "Random Forest": {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [5, 10, 20, None],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", "log2"]
    },

    "SVM": {
        "classifier__C": [0.1, 1, 10, 100],
        "classifier__gamma": ["scale", 0.001, 0.01, 0.1, 1],
        "classifier__kernel": ["rbf"]
    }
}


def run_grid_search(X_train, y_train, pipelines, folds, baseline_results, root):
    optimized_results = []
    models = {}
    for name, pipeline in pipelines.items():
        search = GridSearchCV(
            pipeline, PARAM_GRIDS[name], scoring="f1_macro", cv=folds,
            n_jobs=-1, refit=True, return_train_score=True,
        )
        search.fit(X_train, y_train)
        models[name] = search.best_estimator_
        optimized_results.append({
            "Classifier": name,
            "Best parameters": json.dumps(search.best_params_),
            "Mean Macro-F1": search.best_score_,
            "SD": search.cv_results_["std_test_score"][search.best_index_],
        })

    optimized_results = pd.DataFrame(optimized_results)

    comparison = baseline_results[
        ["Classifier", "Mean Macro-F1", "SD"]
    ].merge(
        optimized_results,
        on="Classifier",
        suffixes=("_default", "_optimized")
    )

    comparison["Improvement"] = (
        comparison["Mean Macro-F1_optimized"]
        - comparison["Mean Macro-F1_default"]
    )

    save_csv(comparison, root / "optimized_scores.csv")
    return models


def save_models(models, X_test, y_test, models_dir):
    models_dir.mkdir(exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, models_dir / f"{name}.joblib", compress=3)
    joblib.dump((X_test, y_test, list(models)), models_dir / "holdout.joblib")
