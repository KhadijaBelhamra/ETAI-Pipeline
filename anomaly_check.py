"""
Do the most unusual people reoffend more? Scores every development row with each detector and
compares the reoffending rate of the top 5% most unusual people with everyone else.

    python anomaly_check.py [config.yaml]

(Descriptive only: the detector sees the whole development set here, no model is evaluated.)
"""
import sys

import numpy as np
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from main import load_config
from src.data import load_data
from src.preprocessing import (
    add_engineered_features, build_preprocessor, clean_dataset, drop_duplicate_rows,
    split_dev_test, split_features_target,
)

config = load_config(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
df = clean_dataset(load_data(config["data"]["path"]), config["diagnostics"])
df = drop_duplicate_rows(df, config["diagnostics"].get("id_column"))
engineered = config["preprocessing"].get("engineered_features", [])
df = add_engineered_features(df, engineered)
X, y, extras = split_features_target(df, config["data"], config["preprocessing"].get("mnar_indicator_sources", []))
X_dev, _, y_dev, _, _, _ = split_dev_test(X, y, extras, config["test_set"]["size"], config["test_set"]["random_state"])

Z = build_preprocessor(config["preprocessing"]).fit_transform(X_dev, y_dev)
scores = {"isolation_forest": -IsolationForest(random_state=42).fit(Z).score_samples(Z),
          "lof": -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Z).negative_outlier_factor_}

y_dev = np.asarray(y_dev)
print(f"All {len(y_dev)} development rows: {y_dev.mean():.1%} are positive (reoffend)\n")
for method, s in scores.items():
    top = s >= np.percentile(s, 95)
    print(f"{method:<17s} top 5% ({top.sum()} people): {y_dev[top].mean():.1%} positive   |   "
          f"the other {(~top).sum()}: {y_dev[~top].mean():.1%} positive")