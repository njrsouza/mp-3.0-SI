"""Testes automatizados da Etapa 4 — K-Prototypes em dados mistos e estudo de gamma."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_prep import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    build_unsupervised_views,
    load_principal_cohort_unsupervised,
)
from src.kprototypes_exp import (
    cramers_v,
    evaluate_kprototypes_gamma_and_init,
    numeric_variance_explained,
    sweep_kprototypes_k,
)
from src.metrics import compute_gower_distance_matrix


def test_cramers_v_and_numeric_r2_bounds():
    a = pd.Series(["X", "X", "Y", "Y", "Z", "Z"])
    assert np.isclose(cramers_v(a, a), 1.0)
    X_num = np.array([[0.0], [0.0], [10.0], [10.0]])
    lbl = np.array([0, 0, 1, 1])
    assert np.isclose(numeric_variance_explained(X_num, lbl), 1.0)


def test_sweep_kprototypes_rejects_churn():
    df_bad = pd.DataFrame({"num": [0.1, 0.2, 0.8, 0.9], "cat": ["A", "A", "B", "B"], "churn": [0, 0, 1, 1]})
    D = np.zeros((4, 4))
    with pytest.raises(ValueError, match="VIOLAÇÃO NÃO-SUPERVISIONADA"):
        sweep_kprototypes_k(df_bad, [1], df_bad[["num"]], D, df_bad[["cat"]], k_range=[2])


def test_kprototypes_sweep_and_gamma_tradeoff_on_sample():
    df_clean, _ = load_principal_cohort_unsupervised()
    sample = df_clean.iloc[:250].copy().reset_index(drop=True)
    bundle = build_unsupervised_views(sample)

    kp_df = bundle.views["kprototypes_native"]
    cat_idx = bundle.views["kprototypes_categorical_indices"]
    X_enc = bundle.views["mixed_encoded_zscore"]
    df_cat = kp_df.iloc[:, cat_idx]
    D_gower = compute_gower_distance_matrix(sample[NUMERIC_COLS], sample[CATEGORICAL_COLS + BINARY_COLS])

    df_res, voting, labels_map, _ = sweep_kprototypes_k(
        kp_df,
        cat_idx,
        X_enc,
        D_gower,
        df_cat,
        k_range=[2, 3, 4],
        n_init=2,
        max_iter=20,
    )
    assert list(df_res["k"]) == [2, 3, 4]
    assert df_res["silhouette"].notna().all()
    assert voting["majority_k"] in [2, 3, 4]
    assert len(labels_map[voting["majority_k"]]) == 250

    gamma_df, init_df, _ = evaluate_kprototypes_gamma_and_init(
        kp_df,
        cat_idx,
        X_enc,
        D_gower,
        df_cat,
        k=3,
        gamma_grid=[0.1, 1.0, 3.0],
    )
    assert len(gamma_df) == 3
    assert len(init_df) == 4
    # Gamma grande deve gerar maior associação categórica que gamma muito pequeno
    cv_low = float(gamma_df.loc[gamma_df["gamma"] == 0.1, "categorical_cramers_v_mean"].iloc[0])
    cv_high = float(gamma_df.loc[gamma_df["gamma"] == 3.0, "categorical_cramers_v_mean"].iloc[0])
    assert cv_high >= cv_low
