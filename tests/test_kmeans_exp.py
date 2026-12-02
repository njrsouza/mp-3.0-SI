"""Testes automatizados da Etapa 3 — K-Means, votação das 5 métricas e estabilidade."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_prep import build_unsupervised_views, load_principal_cohort_unsupervised
from src.kmeans_exp import evaluate_kmeans_initialization_sensitivity, sweep_kmeans_k


def test_sweep_kmeans_rejects_churn_column():
    df_bad = pd.DataFrame({"a": [0.1, 0.2, 0.9, 1.0], "churn": [0, 0, 1, 1]})
    with pytest.raises(ValueError, match="VIOLAÇÃO NÃO-SUPERVISIONADA"):
        sweep_kmeans_k(df_bad, k_range=[2, 3])


def test_sweep_kmeans_returns_all_five_metrics_and_valid_vote():
    df_clean, _ = load_principal_cohort_unsupervised()
    bundle = build_unsupervised_views(df_clean)
    X_sample = bundle.views["numeric_scaled"].iloc[:400].copy()

    df_res, voting, labels_map = sweep_kmeans_k(X_sample, k_range=[2, 3, 4, 5], n_init=5)
    assert list(df_res["k"]) == [2, 3, 4, 5]
    for col in ["inertia_or_cost", "silhouette", "calinski_harabasz", "davies_bouldin", "bic"]:
        assert df_res[col].notna().all()
    assert voting["majority_k"] in [2, 3, 4, 5]
    assert len(labels_map[voting["majority_k"]]) == 400


def test_kmeans_init_sensitivity_runs_and_reports_ari():
    df_clean, _ = load_principal_cohort_unsupervised()
    bundle = build_unsupervised_views(df_clean)
    X_sample = bundle.views["numeric_scaled"].iloc[:400].to_numpy()

    init_df = evaluate_kmeans_initialization_sensitivity(X_sample, k=3, seeds=[1, 2, 3, 4])
    assert len(init_df) == 5
    assert (init_df["ari_stability_mean"] >= -1.0).all()
    assert (init_df["ari_stability_mean"] <= 1.0001).all()
    assert set(init_df["init"]) == {"random", "k-means++"}
