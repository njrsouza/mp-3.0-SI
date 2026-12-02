"""Testes automatizados da Etapa 6 — Perfilamento e validação anti-vazamento."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.comparison_eda import build_cluster_profile_table
from src.data_prep import load_principal_cohort_unsupervised


def test_build_cluster_profile_table_rejects_churn():
    df_bad = pd.DataFrame({"mensalidade_rs": [50.0, 90.0], "churn": [0, 1]})
    with pytest.raises(ValueError, match="VIOLAÇÃO NÃO-SUPERVISIONADA"):
        build_cluster_profile_table(df_bad, np.array([0, 1]), "bad_model")


def test_build_cluster_profile_table_sums_to_100_percent():
    df_clean, _ = load_principal_cohort_unsupervised()
    sub = df_clean.iloc[:200].copy().reset_index(drop=True)
    labels = np.array([0] * 100 + [1] * 80 + [-1] * 20)
    prof = build_cluster_profile_table(sub, labels, "teste")

    assert len(prof) == 3
    assert "Ruído (-1)" in set(prof["cluster_nome"])
    assert int(prof["n_clientes"].sum()) == 200
    assert np.isclose(prof["pct_base"].sum(), 100.0, atol=0.1)
