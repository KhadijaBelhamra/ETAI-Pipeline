"""Preprocessing: from raw data to model-ready data.

Two kinds of steps, kept apart on purpose:
  - Learn-nothing steps (`clean_dataset`, `split_features_target`): safe on the whole
    dataset, and they work on label-free inference data (`y` is then `None`).
  - Learned steps (imputation, encoding, scaling): live inside `build_preprocessor`'s
    ColumnTransformer, which sits in the model Pipeline. They are re-fitted on each CV
    fold's training part and never see the validation fold or the locked test set.

`sensitive_attr` (e.g. race, sex) is kept out of the model features and returned separately,
so it can be used for fairness auditing (see src/evaluate.py).
"""
import numpy as np
import pandas as pd
from category_encoders import CountEncoder
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (makes IterativeImputer importable)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder,
)


def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Apply `{column: {"min": ..., "max": ...}}` domain rules (either bound optional) and
    set violations to NaN **in place** on `df`.

    Returns a small report with the number of violations per column.
    """
    report_rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)
        violations = numeric.notna() & ~(lower_ok & upper_ok)
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)


def _canonicalize_categories(df: pd.DataFrame, columns_and_maps: dict, placeholder_tokens: set) -> pd.DataFrame:
    """Strip, lowercase-match and map category labels; placeholder tokens become NaN."""
    out = df.copy()
    for col, mapping in columns_and_maps.items():
        if col not in out.columns:
            continue
        cleaned = out[col].astype(str).str.strip()
        lowered = cleaned.str.lower()
        out[col] = lowered.map(mapping).fillna(cleaned)
        out.loc[out[col].astype(str).str.strip().isin(placeholder_tokens), col] = np.nan
    return out


def clean_dataset(df: pd.DataFrame, diagnostics_config: dict) -> pd.DataFrame:
    """
    Config-driven cleaning: numeric-text conversion, domain-rule violations -> NaN,
    category standardisation, and redundant-column removal.

    Row-preserving (every input row comes out, in order) and target-agnostic, so it is
    safe on inference data. Duplicate removal is training-only: see `drop_duplicate_rows`.
    """
    out = df.copy()
    placeholder_tokens = set(diagnostics_config.get("placeholder_tokens", []))

    for col in diagnostics_config.get("numeric_text_columns", []):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col].replace(list(placeholder_tokens), np.nan), errors="coerce")

    # Text columns whose placeholder tokens (e.g. "?") mean "unknown", whether or not the column
    # has category-standardisation rules: whitespace is stripped, the placeholder becomes NaN.
    for col in diagnostics_config.get("placeholder_columns", []):
        if col in out.columns:
            text = out[col].where(out[col].isna(), out[col].astype(str).str.strip())
            out[col] = text.where(~text.isin(placeholder_tokens), np.nan)

    flag_invalid_values(out, diagnostics_config.get("validity_rules", {}))

    out = _canonicalize_categories(out, diagnostics_config.get("canonical_categories", {}), placeholder_tokens)

    columns_to_drop = [c for c in diagnostics_config.get("redundant_columns", []) if c in out.columns]
    return out.drop(columns=columns_to_drop)


def drop_duplicate_rows(df: pd.DataFrame, id_column: str = None) -> pd.DataFrame:
    """
    TRAINING DATA ONLY. Drop exact duplicate rows and repeated ids (keeping the first) so
    the same person is not counted twice or split across dev and test. Run before
    `split_dev_test`; never on data you must predict, where every row needs a prediction.
    """
    out = df.drop_duplicates()
    if id_column and id_column in out.columns:
        out = out.drop_duplicates(subset=id_column, keep="first")
    return out


def add_missingness_indicators(df: pd.DataFrame, mnar_indicator_sources: list) -> pd.DataFrame:
    """Add a `<col>_was_missing` flag for each listed column, before it is imputed."""
    out = df.copy()
    for col in mnar_indicator_sources:
        if col in out.columns:
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out


def _flag(condition: pd.Series, *sources: pd.Series) -> pd.Series:
    """0/1 flag that stays NaN wherever any of the source values is NaN (so it gets imputed)."""
    known = pd.concat(sources, axis=1).notna().all(axis=1)
    return condition.astype(float).where(known)


# Engineered features: each one is a row-wise function of the cleaned columns. Nothing is
# learned from the data (no means, no quantiles), so they are leak-safe on the whole dataset
# and also work on label-free inference data. NaN inputs give NaN outputs; the numeric
# pipeline imputes them later, inside each CV fold.
_ENGINEERED = {
    # recidivism is strongly skewed towards few priors: log compresses the long tail
    "log_priors": lambda d: np.log1p(d["priors_count"]),
    # any prior offence at all (separates "none" from "some" better than the raw count)
    "has_priors": lambda d: _flag(d["priors_count"] > 0, d["priors_count"]),
    # offence rate: priors per year of adult life (age 18 = 1, so no division by zero)
    "priors_per_adult_year": lambda d: d["priors_count"] / (d["age"] - 17).clip(lower=1),
    # any juvenile record, and a juvenile felony specifically
    "has_juvenile_record": lambda d: _flag(
        d[["juv_fel_count", "juv_misd_count", "juv_other_count"]].sum(axis=1, min_count=3) > 0,
        d[["juv_fel_count", "juv_misd_count", "juv_other_count"]].sum(axis=1, min_count=3)),
    "has_juvenile_felony": lambda d: _flag(d["juv_fel_count"] > 0, d["juv_fel_count"]),
    # young AND already several priors: an interaction that linear models cannot form alone
    "young_with_priors": lambda d: _flag((d["age"] < 25) & (d["priors_count"] >= 2),
                                         d["age"], d["priors_count"]),
}


def add_engineered_features(df: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    """
    Add the engineered features named in config.yaml's `preprocessing.engineered_features`.
    Run after `clean_dataset` (it needs clean numeric columns). `build_preprocessor` adds the
    same names to the numeric features, so one list in the YAML switches them on or off.
    """
    unknown = [n for n in feature_names if n not in _ENGINEERED]
    if unknown:
        raise ValueError(f"Unknown engineered features: {unknown}. Options: {list(_ENGINEERED)}")
    out = df.copy()
    for name in feature_names:
        out[name] = _ENGINEERED[name](out)
    return out


def split_features_target(df: pd.DataFrame, data_config: dict, mnar_indicator_sources: list):
    """
    Return (X, y, extras). `extras` holds the sensitive attribute and, if the config names one
    (`data.fairness.benchmark_column`, e.g. COMPAS's score_text), the benchmark's column, both
    for the fairness report. `y` is `None` when the target column is absent.
    """
    target = data_config["target"]
    sensitive_attr = data_config["sensitive_attr"]
    drop_columns = data_config.get("drop_columns", [])

    df = add_missingness_indicators(df, mnar_indicator_sources)
    y = df[target] if target in df.columns else None

    benchmark_column = (data_config.get("fairness") or {}).get("benchmark_column")
    extras_cols = [c for c in [sensitive_attr, benchmark_column] if c and c in df.columns]
    extras = df[extras_cols].copy() if extras_cols else None

    always_drop = set(drop_columns) | {target, sensitive_attr}
    feature_cols = [c for c in df.columns if c not in always_drop]
    X = df[feature_cols]
    return X, y, extras


_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

# Each factory takes a seed (only the target encoder uses it). sklearn's TargetEncoder
# cross-fits during fit, so a row's own label never leaks into its own encoded value.
_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: CountEncoder(handle_unknown=0, handle_missing=0),
    "target": lambda seed: TargetEncoder(target_type="binary", cv=5, random_state=seed),
}


# Numeric imputers, chosen by `preprocessing.imputation.numeric_strategy` in the YAML. "iterative" is
# MICE with one completed dataset; "random_forest" is the missForest idea (each column predicted from
# the others by a random forest). All of them learn from the features only, never from the target,
# so they run unchanged inside cross-validation and on new people.
_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median"),
    "mean": lambda cfg, seed: SimpleImputer(strategy="mean"),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("n_neighbors", 5)),
    "iterative": lambda cfg, seed: IterativeImputer(max_iter=cfg.get("max_iter", 10), random_state=seed),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Build an unfitted ColumnTransformer (scale -> impute numerics, impute -> encode
    categoricals, pass missingness flags through) from config.yaml's `preprocessing`
    section. The numeric columns are scaled first, so distance-based imputers (KNN) compare
    columns on one scale (the scalers ignore NaN when they learn the scale). Fitting happens
    inside the model Pipeline, on training data only.
    """
    encoder_name = preprocessing_config["encoder"]
    scaler_name = preprocessing_config["scaler"]
    numeric_features = list(preprocessing_config["numeric_features"])
    numeric_features += [f for f in preprocessing_config.get("engineered_features", [])
                         if f not in numeric_features]
    categorical_features = preprocessing_config["categorical_features"]
    mnar_indicator_sources = preprocessing_config.get("mnar_indicator_sources", [])
    imputation = preprocessing_config.get("imputation", {})

    scaler_factory = _SCALERS[scaler_name]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory
    encoder = _ENCODERS[encoder_name](preprocessing_config.get("random_state"))

    numeric_strategy = imputation.get("numeric_strategy", "median")
    if numeric_strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric_strategy: {numeric_strategy}. Options: {list(_NUMERIC_IMPUTERS)}")

    numeric_pipeline = Pipeline([
        ("scale", scaler),
        ("impute", _NUMERIC_IMPUTERS[numeric_strategy](imputation, preprocessing_config.get("random_state"))),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("categorical_strategy", "most_frequent"))),
        ("encode", encoder),
    ])

    indicator_cols = [f"{c}_was_missing" for c in mnar_indicator_sources]

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
        ("indicators", "passthrough", indicator_cols),
    ])


class AnomalyScore(TransformerMixin, BaseEstimator):
    """
    Appends one column, `anomaly_score`, to the preprocessed features: how unusual each row is
    compared with the training rows (higher = more unusual). `method` is "isolation_forest"
    (the score is the theory's s(x), about 0.5 for ordinary rows and close to 1 for anomalies)
    or "lof" (the Local Outlier Factor, about 1 for ordinary rows; `n_neighbors` should be
    larger than the largest group of identical rows). The detector is fitted on the training
    rows only and then scores any rows, so it runs unchanged in CV and on data to predict.
    """

    def __init__(self, method: str = "isolation_forest", n_neighbors: int = 20, random_state=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(random_state=self.random_state)
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof")
        self.detector_.fit(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None):
        """Fits on X and scores it. LOF scores its own training rows without counting each row as its own neighbour."""
        self.fit(X)
        if self.method == "lof":
            return np.column_stack([X, -self.detector_.negative_outlier_factor_])
        return self.transform(X)

    def transform(self, X):
        return np.column_stack([X, -self.detector_.score_samples(X)])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")


def split_dev_test(X, y, extras, test_size: float, random_state: int):
    """
    Stratified split into a development set and a locked test set, keeping X, y and
    `extras` row-aligned. The test set is never used to fit, tune or choose anything;
    its size and seed live in config.yaml's `test_set` section.
    """
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = train_test_split(
        X, y, extras, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_dev, X_test, y_dev, y_test, extras_dev, extras_test