import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer

# Trūkstamų z reikšmių užpildymas mediana
imputer = ColumnTransformer(
    transformers=[
        ("z_imputer", SimpleImputer(strategy="median"), ["z"])
    ],
    remainder="passthrough",
    verbose_feature_names_out=False
).set_output(transform="pandas")


def recompute_derived_features(X):
    """Perskaičiuoja išvestinius požymius po reikšmių užpildymo."""

    X = X.copy()

    x = X["x"]
    y = X["y"]
    z = X["z"]

    X["volume_xyz"] = x * y * z

    X["area_xy"] = x * y
    X["area_xz"] = x * z
    X["area_yz"] = y * z

    X["price_per_carat"] = X["price"] / X["carat"]
    X["length_width_ratio"] = x / y
    X["depth_ratio"] = z / ((x + y) / 2)
    X["table_depth_ratio"] = X["table"] / X["depth"]

    X["carat_per_volume"] = X["carat"] / X["volume_xyz"]
    X["price_per_volume"] = X["price"] / X["volume_xyz"]

    X["mean_dimension"] = (x + y + z) / 3

    mean = X["mean_dimension"]

    X["dimension_cv"] = np.sqrt(
        ((x - mean)**2 + (y - mean)**2 + (z - mean)**2) / 3
    ) / mean

    return X


derived_transformer = FunctionTransformer(
    recompute_derived_features,
    validate=False
)