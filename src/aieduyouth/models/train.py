from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aieduyouth.config import PRIMARY_SUCCESS_CLASS, RANDOM_STATE


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_modeling(processed_csv: Path, outputs_models: Path, outputs_tables: Path) -> dict[str, str]:
    outputs_models.mkdir(parents=True, exist_ok=True)
    outputs_tables.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(processed_csv)

    features = [
        "StudentLevel",
        "TaskType",
        "Discipline",
        "SessionLengthMin",
        "Session_Success_Rate",
        "Task_Difficulty_Flag",
        "Level_Task_Match",
        "AI_Usage_Intensity",
    ]
    target = (df["FinalOutcome"] == PRIMARY_SUCCESS_CLASS).astype(int)
    X = df[features].copy()

    categorical_cols = ["StudentLevel", "TaskType", "Discipline"]
    numeric_cols = [col for col in features if col not in categorical_cols]

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numeric_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    clf = Pipeline(
        steps=[
            ("prep", preprocess),
            ("logreg", LogisticRegression(max_iter=1200, random_state=RANDOM_STATE)),
        ]
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }

    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"])
    cm_path = outputs_tables / "rq3_confusion_matrix.csv"
    cm_df.to_csv(cm_path)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(clf, X, target, cv=cv, scoring="f1")
    metrics["cv_f1_mean"] = float(np.mean(cv_scores))
    metrics["cv_f1_std"] = float(np.std(cv_scores))

    metrics_path = outputs_models / "logistic_metrics.json"
    _save_json(metrics_path, metrics)

    cluster_input = df[numeric_cols].fillna(df[numeric_cols].median(numeric_only=True))
    scaler = StandardScaler()
    z = scaler.fit_transform(cluster_input)

    silhouette_by_k: dict[int, float] = {}
    best_k = 2
    best_score = -1.0
    for k in range(2, 8):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init="auto")
        labels = km.fit_predict(z)
        score = silhouette_score(z, labels)
        silhouette_by_k[k] = float(score)
        if score > best_score:
            best_score = score
            best_k = k

    best_km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init="auto")
    df["cluster"] = best_km.fit_predict(z)
    clusters_path = outputs_tables / "kmeans_clusters.csv"
    df[["cluster", "StudentLevel", "TaskType", "Discipline", "SessionLengthMin"]].to_csv(
        clusters_path,
        index=False,
    )

    clustering_summary = {
        "best_k": best_k,
        "best_silhouette": best_score,
        "silhouette_by_k": silhouette_by_k,
    }
    clustering_path = outputs_models / "kmeans_summary.json"
    _save_json(clustering_path, clustering_summary)

    return {
        "logistic_metrics": str(metrics_path),
        "confusion_matrix": str(cm_path),
        "kmeans_clusters": str(clusters_path),
        "kmeans_summary": str(clustering_path),
    }
