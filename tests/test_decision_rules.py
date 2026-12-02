"""Testes automatizados da Etapa 7 — Árvore explicadora, poda e extração de regras sem churn."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_prep import load_principal_cohort_unsupervised
from src.decision_rules import (
    fit_and_prune_surrogate_tree,
    prepare_interpretable_features,
)


def test_prepare_interpretable_features_rejects_churn():
    df_bad = pd.DataFrame({"mensalidade_rs": [50.0, 90.0], "churn": [0, 1]})
    with pytest.raises(ValueError, match="VIOLAÇÃO NÃO-SUPERVISIONADA"):
        prepare_interpretable_features(df_bad)


def test_surrogate_tree_extracts_clean_rules_with_100pct_coverage():
    df_clean, _ = load_principal_cohort_unsupervised()
    sub = df_clean.iloc[:400].copy().reset_index(drop=True)
    X = prepare_interpretable_features(sub)
    # Rótulos sintéticos de clusters baseados em regras simples das features (sem churn)
    y = ((sub["mensalidade_rs"] > 85.0) & (sub["fibra_optica"] == 1)).astype(int).to_numpy()

    res = fit_and_prune_surrogate_tree(X, y, ["Cluster 1", "Cluster 2"], max_leaves_interpretable=6)
    rules_df = res["rules_df"]

    assert len(rules_df) >= 2
    assert int(rules_df["n_clientes"].sum()) == 400
    assert np.isclose(rules_df["cobertura_pct"].sum(), 100.0, atol=0.1)
    assert res["selected_tree_stats"]["cv_acc_mean"] > 0.95
    assert "churn" not in res["tree_text"].lower()
