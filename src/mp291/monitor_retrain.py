"""
Stage 4: Monitoring, drift detection (PSI), v2 retraining, promotion rule,
holdout predictions, and findings.yaml completion.

Run this script end-to-end:
    python src/mp291/monitor_retrain.py

It will:
  1. Compute PSI for every numeric column (cleaned train vs later.csv, 10 bins).
  2. Evaluate v1 MAE on later.csv by destination group.
  3. Retrain v2 on cleaned train + first 70% of later.csv (sorted by date).
  4. Compare v1 vs v2 on the last 30% of later.csv.
  5. Apply the promotion rule (promote if v2 MAE is >= 15% lower than v1).
  6. If promoted: register v2 and set @champion alias.
  7. Produce predictions/holdout_predictions.csv from the @champion model.
  8. Update reports/findings.yaml with all monitoring values.
"""

import hashlib
import os
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Make sure src/ is importable
ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mp291.clean import clean_dataframe, load_and_clean_data
from mp291.train import build_pipeline


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PARAMS_PATH = ROOT / "params.yaml"
with open(PARAMS_PATH) as f:
    CONFIG = yaml.safe_load(f)

NUM_COLS = CONFIG["train"]["numeric_cols"]
CAT_COLS = CONFIG["train"]["categorical_cols"]
TARGET = CONFIG["train"]["target_col"]
MODEL_PATH = ROOT / CONFIG["model"]["model_path"]
TRACKING_URI = "sqlite:///" + str(ROOT / "mlflow.db")
REGISTERED_NAME = CONFIG["model"]["registered_model_name"]
EXPERIMENT_NAME = CONFIG["model"]["experiment_name"]

TRAIN_PATH = ROOT / CONFIG["data"]["raw_train_path"]
LATER_PATH = ROOT / CONFIG["data"]["raw_later_path"]
HOLDOUT_PATH = ROOT / CONFIG["data"]["raw_holdout_path"]
FINDINGS_PATH = ROOT / "reports" / "findings.yaml"
FINDINGS_ROOT_PATH = ROOT / "findings.yaml"
HOLDOUT_OUT = ROOT / "predictions" / "holdout_predictions.csv"


# ---------------------------------------------------------------------------
# 1. PSI helper
# ---------------------------------------------------------------------------
def calculate_psi(expected: pd.Series, actual: pd.Series, num_bins: int = 10) -> float:
    """
    Population Stability Index between expected (train) and actual (later).
    Uses 10 quantile-based bins derived from the expected distribution.
    """
    exp = expected.dropna().values
    act = actual.dropna().values

    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(exp, quantiles)
    # make edges unique and add sentinels
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) < 2:
        return 0.0
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=bin_edges)
    act_counts, _ = np.histogram(act, bins=bin_edges)

    exp_pct = np.where(exp_counts == 0, 1e-4, exp_counts / len(exp))
    act_pct = np.where(act_counts == 0, 1e-4, act_counts / len(act))

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 6)


# ---------------------------------------------------------------------------
# 2. Main Stage 4 routine
# ---------------------------------------------------------------------------
def run_stage4():
    # ---- Load & clean data -------------------------------------------------
    print("Loading and cleaning data...")
    train_clean = load_and_clean_data(str(TRAIN_PATH), is_train=True)

    later_raw = pd.read_csv(LATER_PATH)
    later_raw["date"] = pd.to_datetime(later_raw["date"])
    later_sorted = later_raw.sort_values("date").reset_index(drop=True)
    later_clean = clean_dataframe(later_sorted, is_train=False)

    holdout_df = pd.read_csv(HOLDOUT_PATH)

    print(f"Train (cleaned): {train_clean.shape}")
    print(f"Later (cleaned, sorted): {later_clean.shape}")
    print(f"Holdout: {holdout_df.shape}")

    # ---- 1. PSI per numeric column -----------------------------------------
    print("\n--- PSI (cleaned train vs later.csv, 10 bins) ---")
    psi_results = {}
    for col in NUM_COLS:
        psi_val = calculate_psi(train_clean[col], later_clean[col], num_bins=10)
        psi_results[col] = psi_val
        print(f"  {col}: {psi_val:.6f}")

    most_drifted = max(psi_results, key=psi_results.get)
    print(f"  Most drifted feature: {most_drifted} ({psi_results[most_drifted]:.6f})")

    # ---- 2. v1 MAE on later.csv by destination -----------------------------
    print("\n--- v1 MAE on later.csv by destination ---")
    v1_model = joblib.load(MODEL_PATH)

    X_later = later_clean[NUM_COLS + CAT_COLS]
    y_later = later_clean[TARGET]
    later_preds_v1 = v1_model.predict(X_later)
    later_clean = later_clean.copy()
    later_clean["v1_pred"] = later_preds_v1

    mae_by_group = {}
    for dest in ["Metro", "Tier-2", "Rural"]:
        sub = later_clean[later_clean["destination"] == dest]
        mae = float(mean_absolute_error(sub[TARGET], sub["v1_pred"]))
        mae_by_group[dest] = round(mae, 4)
        print(f"  {dest}: MAE = {mae:.4f}")

    worst_group = max(mae_by_group, key=mae_by_group.get)
    print(f"  Worst served group: {worst_group}")

    # ---- 3. Train/test split of later.csv (70/30 by date) ------------------
    n = len(later_clean)
    n_train = int(0.7 * n)
    later_train_part = later_clean.iloc[:n_train]
    later_test_part = later_clean.iloc[n_train:]
    print(f"\nLater split -> train portion: {len(later_train_part)}, test portion: {len(later_test_part)}")

    combined_train = pd.concat([train_clean, later_train_part], ignore_index=True)

    X_check = later_test_part[NUM_COLS + CAT_COLS]
    y_check = later_test_part[TARGET]

    # v1 MAE on check set
    v1_check_preds = v1_model.predict(X_check)
    mae_v1_check = round(float(mean_absolute_error(y_check, v1_check_preds)), 4)
    print(f"\n--- Comparison on last 30% of later.csv ---")
    print(f"  v1 MAE: {mae_v1_check:.4f}")

    # ---- 4. Train v2 -------------------------------------------------------
    print("\nTraining v2 on cleaned train + first 70% of later.csv...")
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    data_sha256 = hashlib.sha256(open(TRAIN_PATH, "rb").read()).hexdigest()

    v2_regressor = Ridge(alpha=10.0, random_state=42)
    v2_pipeline = build_pipeline(v2_regressor, NUM_COLS, CAT_COLS)

    with mlflow.start_run(run_name="v2_retrain") as run:
        v2_pipeline.fit(combined_train[NUM_COLS + CAT_COLS], combined_train[TARGET])
        v2_check_preds = v2_pipeline.predict(X_check)
        mae_v2_check = round(float(mean_absolute_error(y_check, v2_check_preds)), 4)

        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_type", "Ridge")
        mlflow.log_param("alpha", 10.0)
        mlflow.log_param("training_set", "train+later_70pct")
        mlflow.log_metric("mae", mae_v2_check)
        mlflow.log_metric("mae_v2_check", mae_v2_check)
        mlflow.log_metric("mae_v1_check", mae_v1_check)

        mlflow.sklearn.log_model(
            v2_pipeline,
            artifact_path="model",
            serialization_format="cloudpickle",
        )
        v2_run_id = run.info.run_id

    print(f"  v2 MAE: {mae_v2_check:.4f}")
    print(f"  v2 run ID: {v2_run_id}")

    # ---- 5. Promotion rule --------------------------------------------------
    relative_improvement = (mae_v1_check - mae_v2_check) / mae_v1_check
    print(f"\n  Relative improvement: {relative_improvement:.2%}")

    if relative_improvement >= 0.15:
        decision = "promote"
        print("  Decision: PROMOTE v2 -> @champion")

        # Register v2
        model_uri = f"runs:/{v2_run_id}/model"
        mv2 = mlflow.register_model(model_uri, REGISTERED_NAME)
        v2_version = int(mv2.version)

        # Remove champion from v1, assign to v2
        client.set_registered_model_alias(REGISTERED_NAME, "champion", v2_version)
        print(f"  Registered v2 as version {v2_version} with alias @champion")

        # Save new champion model to disk
        joblib.dump(v2_pipeline, MODEL_PATH)
        champion_model = v2_pipeline
        champion_version = v2_version
    else:
        decision = "keep"
        print("  Decision: KEEP v1 as @champion (improvement < 15%)")
        champion_model = v1_model
        # v1 is still version 1 in the registry
        mv1 = client.get_model_version_by_alias(REGISTERED_NAME, "champion")
        champion_version = int(mv1.version)

    print(f"\n  Champion version: {champion_version}")

    # ---- 6. Holdout predictions --------------------------------------------
    print("\n--- Generating holdout predictions ---")
    # Clean holdout the same way as inference (no target, no leaking cols)
    holdout_clean = clean_dataframe(holdout_df, is_train=False)

    # holdout_features.csv may not have all feature cols if some are missing
    missing = [c for c in NUM_COLS + CAT_COLS if c not in holdout_clean.columns]
    if missing:
        print(f"  Warning: missing columns in holdout: {missing}")

    X_holdout = holdout_clean[NUM_COLS + CAT_COLS]
    holdout_preds = champion_model.predict(X_holdout)

    out_df = pd.DataFrame({
        "record_id": holdout_df["record_id"].values,
        "prediction": holdout_preds,
    })
    os.makedirs(HOLDOUT_OUT.parent, exist_ok=True)
    out_df.to_csv(HOLDOUT_OUT, index=False)
    print(f"  Saved {len(out_df)} predictions to {HOLDOUT_OUT}")
    print(out_df.head())

    # ---- 7. Update findings.yaml -------------------------------------------
    print("\n--- Updating findings.yaml ---")
    with open(FINDINGS_PATH) as f:
        findings = yaml.safe_load(f)

    findings["monitoring"]["psi"] = {col: psi_results[col] for col in NUM_COLS}
    findings["monitoring"]["most_drifted_feature"] = most_drifted
    findings["monitoring"]["mae_by_group"] = mae_by_group
    findings["monitoring"]["worst_served_group"] = worst_group
    findings["monitoring"]["mae_v1_on_check"] = mae_v1_check
    findings["monitoring"]["mae_v2_on_check"] = mae_v2_check
    findings["monitoring"]["decision"] = decision
    findings["tracking"]["champion_version"] = champion_version

    for path in [FINDINGS_PATH, FINDINGS_ROOT_PATH]:
        with open(path, "w") as f:
            yaml.dump(findings, f, sort_keys=False, allow_unicode=True)
        print(f"  Written: {path}")

    print("\n=== Stage 4 complete! ===")
    return findings


if __name__ == "__main__":
    run_stage4()
