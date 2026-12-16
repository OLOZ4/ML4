"""Diamond classification, Stage A. Requires NumPy and pandas.

    from preprocessing_a import prepare_data
    X, y = prepare_data("A05.csv")

Remove duplicates and upper price-per-carat outliers before splitting.
Leave learned imputation and scaling to Stage B.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = ("carat", "price", "x", "y", "z")


def agreed_median(candidates, tolerance=0.01):
    """Match the R rule: each retained estimate needs at least one peer."""
    values = np.asarray(candidates, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size < 2:
        return np.nan
    differences = np.abs(values[:, None] - values[None, :])
    matches = differences <= tolerance * values[:, None]
    # Each candidate also matches itself.
    agreed = values[matches.sum(axis=1) >= 2]
    return np.median(agreed) if agreed.size else np.nan


def candidates(d, column):
    """Compute estimates from the other measurements in each affected row."""
    c, p, x, y, z = (d[name] for name in BASE)
    # An absent auxiliary column simply makes its formulas unavailable.
    def get(name):
        return d.get(name, np.nan)

    v = get("volume_xyz")
    pc = get("price_per_carat")
    pv = get("price_per_volume")
    cv = get("carat_per_volume")
    ratio = get("length_width_ratio")
    total = 3 * get("mean_dimension")

    if column == "carat":
        estimates = [p / pc, cv * v, pv * v / pc]
    elif column == "price":
        estimates = [pc * c, pv * v, pc * cv * v]
    elif column == "x":
        estimates = [get("area_xy") / y, get("area_xz") / z,
                     v / (y * z), ratio * y, total - y - z]
    elif column == "y":
        estimates = [get("area_xy") / x, get("area_yz") / z,
                     v / (x * z), x / ratio, total - x - z]
    else:  # z
        estimates = [get("area_xz") / x, get("area_yz") / y,
                     v / (x * y), get("depth_ratio") * (x + y) / 2,
                     total - x - y]
    return pd.DataFrame(dict(enumerate(estimates)), index=d.index)


def reconstruct_from_formulas(X):
    """Only use same-row information. Never overwrite observed valid bases."""
    X = X.copy()
    # Each successful pass fills at least one of the five bases for that row.
    # Keep original auxiliary measurements intact for later passes.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(len(BASE)):
            filled = 0
            for col in BASE:
                missing = X[col].isna()
                if not missing.any():
                    continue
                estimates = candidates(X.loc[missing], col)
                repaired = estimates.apply(agreed_median, axis=1)
                X.loc[missing, col] = repaired
                filled += repaired.notna().sum()
            if filled == 0:
                break
    return X


def prepare_data(path, *, id_col=None, verbose=True):
    """Perskaito CSV, pritaiko apdorojimą (sutvarko formatavimą, ištrina dublikatus ir neteisingas reikšmes, atkuria reikšmes pagal formules (kol kas be regresijų)"""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, index_col=id_col)

    # 1. Pašalinam EUR simbolį iš price stulpelio
    raw["price"] = raw["price"].str.replace("€", "", regex=False)

    # 2. Panaikinam dublikatus
    raw = raw.drop_duplicates(keep="first")
    y = raw.pop("class").str.strip()

    # 3. Paverčiam stulpelius į skaičius
    X = raw.apply(lambda s: pd.to_numeric(s.str.strip(), errors="coerce"))
    X = X.astype(float).replace([np.inf, -np.inf], np.nan)

    # 4. Neigiamas ir nulines reikšmes paverčia į NaN (tokios reikšmės fiziškai neįmanomos ir turės būti rekonstruotos
    for col in BASE:
        X[col] = X[col].where(X[col] > 0)

    before = X.isna().sum()
    # 5.1. Rekonstruoja NaN pagal formules
    X = reconstruct_from_formulas(X)

    # 5.2. Perskaičiuojam tūrį
    X["volume_xyz"] = X["x"] * X["y"] * X["z"]

    # 5.3. Pakartojam rekonstrukciją su atkurtais tūriais
    X = reconstruct_from_formulas(X)

    # 6. Kaip 01_pre_processing.r, šaliname tik viršutinę ribą viršijančias eilutes.
    X["price_per_carat"] = X["price"] / X["carat"]
    q1, q3 = X["price_per_carat"].quantile([0.25, 0.75])
    upper_fence = q3 + 1.5 * (q3 - q1)
    keep = X["price_per_carat"] <= upper_fence
    X, y = X.loc[keep], y.loc[keep]

    if verbose:
        print(f"price_per_carat: upper fence = {upper_fence:.2f}, "
              f"removed {(~keep).sum()} rows ({(~keep).mean():.1%})\n")
        print("Class counts:", y.value_counts().to_dict())
        print("\nRows with matching feature vectors (including first occurrences):",
              X.duplicated(keep=False).sum())
        if id_col is not None:
            print("Rows with repeated IDs:", X.index.duplicated(keep=False).sum())
        counts = pd.DataFrame({"before_repair": before, "remaining": X.isna().sum()})
        print("\nMissing values by affected feature:")
        print(counts.loc[before > 0].to_string())

    # Grąžina X (skaitiniai požymiai) ir y (class požymis)
    return X, y


def prepare_split(path, seed):
    features, target = prepare_data(path, verbose=False)
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=seed, stratify=target
    )

    return X_train, X_test, y_train, y_test
