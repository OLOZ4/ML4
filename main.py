from pathlib import Path

from preprocessing_a import prepare_split
from cross_validation import run_cv
from distribution_plots import plot_distributions
from grid_search import run_grid_search, save_models
from test_models import evaluate_models

ROOT = Path(__file__).resolve().parent
SEED = 67


def main():
    X_train, X_test, y_train, y_test = prepare_split(ROOT / "A05.csv", SEED)
    pipelines, folds, baseline = run_cv(X_train, y_train, SEED, ROOT / "classifier_boxplots.png")
    plot_distributions(y_train, y_test, folds, ROOT / "plots")
    models = run_grid_search(X_train, y_train, pipelines, folds, baseline, ROOT)
    save_models(models, X_test, y_test, ROOT / "models")
    evaluate_models(ROOT)


if __name__ == "__main__":
    main()
