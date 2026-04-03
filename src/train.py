from __future__ import annotations

import warnings
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

from xgboost import XGBRegressor

from .config import ID_COLUMN, MODEL_FILE, N_SPLITS, OUTPUTS_DIR, RANDOM_STATE, SCORES_FILE, SUBMISSION_FILE
from .data_loader import load_data
from .features import build_preprocessor, split_features_target

warnings.filterwarnings("ignore")


@dataclass
class ModelResult:
    name: str
    mean_rmse: float
    std_rmse: float


def rmse_from_neg_scores(scores: np.ndarray) -> tuple[float, float]:
    rmse_scores = np.sqrt(-scores)
    return float(rmse_scores.mean()), float(rmse_scores.std())


def get_models() -> dict[str, object]:
    return {
        "random_forest": RandomForestRegressor(
            n_estimators=400,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=500,
            max_depth=None,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": XGBRegressor(
            n_estimators=800,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=1.0,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def evaluate_models(X: pd.DataFrame, y: np.ndarray, preprocessor) -> list[ModelResult]:
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    results: list[ModelResult] = []

    for name, model in get_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", model),
            ]
        )
        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring="neg_mean_squared_error",
            n_jobs=1,
        )
        mean_rmse, std_rmse = rmse_from_neg_scores(scores)
        results.append(ModelResult(name=name, mean_rmse=mean_rmse, std_rmse=std_rmse))
        print(f"{name}: RMSE={mean_rmse:.5f} (+/- {std_rmse:.5f})")

    return sorted(results, key=lambda x: x.mean_rmse)


def build_ensemble(preprocessor):
    base_models = get_models()
    ensemble = VotingRegressor(
        estimators=[
            ("rf", base_models["random_forest"]),
            ("gbr", base_models["gradient_boosting"]),
            ("etr", base_models["extra_trees"]),
            ("xgb", base_models["xgboost"]),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", ensemble),
        ]
    )


def evaluate_ensemble(X: pd.DataFrame, y: np.ndarray, preprocessor) -> ModelResult:
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    ensemble_pipeline = build_ensemble(preprocessor)
    scores = cross_val_score(
        ensemble_pipeline,
        X,
        y,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=1,
    )
    mean_rmse, std_rmse = rmse_from_neg_scores(scores)
    print(f"ensemble_voting: RMSE={mean_rmse:.5f} (+/- {std_rmse:.5f})")
    return ModelResult(name="ensemble_voting", mean_rmse=mean_rmse, std_rmse=std_rmse)


def fit_best_pipeline(X: pd.DataFrame, y: np.ndarray, preprocessor, results: list[ModelResult]):
    best_name = results[0].name

    if best_name == "ensemble_voting":
        best_pipeline = build_ensemble(preprocessor)
    else:
        best_pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", get_models()[best_name]),
            ]
        )

    best_pipeline.fit(X, y)
    return best_pipeline, best_name


def save_submission(model, X_test: pd.DataFrame, test_ids: pd.Series) -> None:
    predictions_log = model.predict(X_test)
    predictions = np.expm1(predictions_log)
    submission = pd.DataFrame({ID_COLUMN: test_ids, "SalePrice": predictions})
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    submission.to_csv(SUBMISSION_FILE, index=False)
    print(f"Saved submission file to: {SUBMISSION_FILE}")


def run_training_pipeline() -> None:
    train_df, test_df = load_data()
    X_train, y_train, X_test, test_ids = split_features_target(train_df, test_df)
    preprocessor = build_preprocessor(X_train)

    print("Evaluating individual models...")
    results = evaluate_models(X_train, y_train, preprocessor)

    print("\nEvaluating ensemble model...")
    ensemble_result = evaluate_ensemble(X_train, y_train, preprocessor)
    results.append(ensemble_result)
    results = sorted(results, key=lambda x: x.mean_rmse)

    scores_df = pd.DataFrame([r.__dict__ for r in results])
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    scores_df.to_csv(SCORES_FILE, index=False)
    print(f"Saved model comparison to: {SCORES_FILE}")

    best_model, best_name = fit_best_pipeline(X_train, y_train, preprocessor, results)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_FILE)
    print(f"Saved best model ({best_name}) to: {MODEL_FILE}")

    save_submission(best_model, X_test, test_ids)
