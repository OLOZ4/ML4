"""
pre_processing.py — duomenų aibės sutvarkymas (ML4, 1 užduotis)

Sutvarko žalią aibę ir grąžina paruoštą DataFrame (BE skaliavimo —
skaliavimas atliekamas kiekvieno CV foldo viduje):
  1. read_raw_data()                — nuskaitymas, "€" nuėmimas, tuščios -> NaN
  2. remove_duplicates()            — dublikatų šalinimas
  3. fill_invalid_values()          — netinkamų reikšmių užpildymas taisyklėmis
  4. remove_outliers()              — išskirčių šalinimas (IQR)
  5. remove_correlated_features()   — koreliuotų požymių šalinimas

Kiekvienas žingsnis spausdina ataskaitą į terminalą.
"""

import os

import numpy as np
import pandas as pd

# projektų šaknis (ML4/) — keliai visur reliatyvūs jai, nepriklausomai
# nuo to, iš kurio katalogo paleistas skriptas (src -> code -> ML4)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# =============================================================================
# NUSTATYMAI (keisk čia)
# =============================================================================
SETTINGS = {
    "input_csv":       os.path.join(PROJECT_ROOT, "code/a05/A05.csv"),
    "output_csv":      os.path.join(PROJECT_ROOT, "code/a05/a05_prepared.csv"),

    # baziniai stulpeliai, kuriuos galima atkurti iš kitų rodiklių
    "base_columns":    ["carat", "price", "x", "y", "z"],

    # išvestiniai požymiai — perskaičiuojami po bazių užpildymo
    "derived": {
        "volume_xyz":         lambda d: d.x * d.y * d.z,
        "area_xy":            lambda d: d.x * d.y,
        "area_xz":            lambda d: d.x * d.z,
        "area_yz":            lambda d: d.y * d.z,
        "price_per_carat":    lambda d: d.price / d.carat,
        "length_width_ratio": lambda d: d.x / d.y,
        "depth_ratio":        lambda d: d.z / ((d.x + d.y) / 2),
        "table_depth_ratio":  lambda d: d.table / d.depth,
        "carat_per_volume":   lambda d: d.carat / d.volume_xyz,
        "price_per_volume":   lambda d: d.price / d.volume_xyz,
        "mean_dimension":     lambda d: (d.x + d.y + d.z) / 3,
        "dimension_cv":       lambda d: np.sqrt(
            ((d.x - d.mean_dimension)**2 + (d.y - d.mean_dimension)**2 +
             (d.z - d.mean_dimension)**2) / 3) / d.mean_dimension,
    },

    # kandidatų formulės kiekvienai bazei (sutampa >=2, klaida < 1 %)
    "candidate_formulas": {
        "carat": [
            lambda d: d.price / d.price_per_carat,
            lambda d: d.carat_per_volume * d.volume_xyz,
            lambda d: d.price_per_volume * d.volume_xyz / d.price_per_carat,
        ],
        "price": [
            lambda d: d.price_per_carat * d.carat,
            lambda d: d.price_per_volume * d.volume_xyz,
            lambda d: d.price_per_carat * d.carat_per_volume * d.volume_xyz,
        ],
        "x": [
            lambda d: d.area_xy / d.y,
            lambda d: d.area_xz / d.z,
            lambda d: d.volume_xyz / (d.y * d.z),
            lambda d: d.length_width_ratio * d.y,
            lambda d: 3 * d.mean_dimension - d.y - d.z,
        ],
        "y": [
            lambda d: d.area_xy / d.x,
            lambda d: d.area_yz / d.z,
            lambda d: d.volume_xyz / (d.x * d.z),
            lambda d: d.x / d.length_width_ratio,
            lambda d: 3 * d.mean_dimension - d.x - d.z,
        ],
        "z": [
            lambda d: d.area_xz / d.x,
            lambda d: d.area_yz / d.y,
            lambda d: d.volume_xyz / (d.x * d.y),
            lambda d: d.depth_ratio * (d.x + d.y) / 2,
            lambda d: 3 * d.mean_dimension - d.x - d.y,
        ],
    },

    # ratai iki fiksuoto taško (nauji užpildymai atveria naujų kandidatų)
    "max_rounds":      10,
    "agreement_tol":   0.01,

    "outlier_column":  "price_per_carat",
    "iqr_multiplier":  1.5,
    "corr_threshold":  0.95,
}


# =============================================================================
# ŽINGSNIS 1: nuskaitymas
# =============================================================================
def read_raw_data(path=None):
    df = pd.read_csv(path or SETTINGS["input_csv"])
    feature_cols = [c for c in df.columns if c != "class"]
    for col in feature_cols:
        text = df[col].astype(str).str.replace("€", "", regex=False).str.strip()
        df[col] = pd.to_numeric(text, errors="coerce")
    print(f"Nuskaityta: {len(df)} eilučių, {len(feature_cols)} požymių")
    return df


# =============================================================================
# ŽINGSNIS 2: dublikatų šalinimas
# =============================================================================
def remove_duplicates(df):
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_removed = n_before - len(df)
    print(f"Dublikatai: pašalinta {n_removed} eilučių "
          f"({100 * n_removed / n_before:.2f} %), liko {len(df)}")
    return df


# =============================================================================
# ŽINGSNIS 3: netinkamų reikšmių užpildymas
# =============================================================================
def _is_valid(series):
    return series.notna() & (series > 0) & np.isfinite(series)


def _fill_from_candidates(candidates, tol):
    """Jei >=2 kandidatai sutinka (< tol paklaida) — jų mediana, kitaip NaN."""
    valid = np.sort(candidates[np.isfinite(candidates) & (candidates > 0)])
    if len(valid) < 2:
        return np.nan
    # paliekam tik tuos, kurie sutinka bent su vienu kitu
    agrees = sum(np.abs(valid - v) <= tol * v for v in valid)
    agreed = valid[agrees >= 2]
    return float(np.median(agreed)) if len(agreed) else np.nan


def _recompute_derived(df):
    for name, fn in SETTINGS["derived"].items():
        df[name] = fn(df)
    return df


def fill_invalid_values(df):
    bases = SETTINGS["base_columns"]
    tol = SETTINGS["agreement_tol"]

    for round_no in range(1, SETTINGS["max_rounds"] + 1):
        print(f"Iteracija {round_no}:")
        n_filled_total = 0

        for col in bases:
            bad_rows = df.index[~_is_valid(df[col])]
            if len(bad_rows) == 0:
                continue

            # visos kandidatų formulės — vektoriškai visoms eilutėms
            cand = np.column_stack([f(df) for f in
                                    SETTINGS["candidate_formulas"][col]])

            filled = 0
            for r in bad_rows:
                value = _fill_from_candidates(cand[r], tol)
                if np.isnan(value):
                    # atsarginė taisyklė: tos pačios klasės mediana
                    same_class = df.loc[df["class"] == df.loc[r, "class"], col]
                    same_class = same_class[_is_valid(same_class)]
                    if len(same_class):
                        value = float(same_class.median())
                if np.isfinite(value) and value > 0:
                    df.loc[r, col] = value
                    filled += 1

            print(f"  {col:<6}: užpildyta {filled} / {len(bad_rows)}")
            n_filled_total += filled

        df = _recompute_derived(df)
        if n_filled_total == 0:
            break

    # patikra: visos bazės turi būti teigiami skaičiai
    assert all(_is_valid(df[c]).all() for c in bases), \
        "Likusios netinkamos bazės!"
    return df


# =============================================================================
# ŽINGSNIS 4: išskirčių šalinimas (IQR)
# =============================================================================
def remove_outliers(df, column=None, multiplier=None):
    column = column or SETTINGS["outlier_column"]
    multiplier = multiplier or SETTINGS["iqr_multiplier"]

    q1, q3 = df[column].quantile([0.25, 0.75])
    fence = q3 + multiplier * (q3 - q1)
    keep = df[column] <= fence
    n_removed = (~keep).sum()

    print(f"{column}: riba Q3 + {multiplier}xIQR = {fence:.2f}, "
          f"šaliname {n_removed} eilutes ({100 * (~keep).mean():.1f} %)")
    return df[keep].reset_index(drop=True)


# =============================================================================
# ŽINGSNIS 5: koreliuotų požymių šalinimas
# =============================================================================
def remove_correlated_features(df, threshold=None):
    threshold = threshold or SETTINGS["corr_threshold"]

    while True:
        feats = [c for c in df.columns if c != "class"]
        if len(feats) < 2:
            break
        corr = df[feats].corr().abs()
        corr_arr = corr.to_numpy().copy()
        np.fill_diagonal(corr_arr, 0)

        if corr_arr.max() < threshold:
            break

        i, j = np.unravel_index(corr_arr.argmax(), corr_arr.shape)
        # pašalinam tą poros narį, kurio vidutinė |r| didesnė
        drop = feats[i] if corr.iloc[i].mean() >= corr.iloc[j].mean() else feats[j]
        other = feats[j] if drop == feats[i] else feats[i]
        print(f"  šaliname {drop:<18} (|r| = {corr_arr[i, j]:.3f} su {other})")
        df = df.drop(columns=drop)

    feats = [c for c in df.columns if c != "class"]
    print(f"Likę požymiai ({len(feats)}): {', '.join(feats)}")
    return df


# =============================================================================
# Pagrindinis įėjimo taškas: visa paruošta eiga vienu kvietimu
# (BE skaliavimo — skaliavimas atliekamas atskirai kiekvieno CV foldo
#  viduje, kad informacija iš validation dalies nutekėtų į modelį)
# =============================================================================
def preprocess(input_csv=None):
    df = read_raw_data(input_csv)
    df = remove_duplicates(df)
    df = fill_invalid_values(df)
    df = remove_outliers(df)
    return remove_correlated_features(df)


if __name__ == "__main__":
    df = preprocess()
    df.to_csv(SETTINGS["output_csv"], index=False)
    print(f"\nIšsaugota: {SETTINGS['output_csv']} "
          f"({len(df)} eilučių, {len(df.columns)} stulpelių)")
