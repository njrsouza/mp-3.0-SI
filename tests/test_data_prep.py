"""Testes automatizados da Etapa 1 — Garantia não-supervisionada e integridade das visões."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_prep import (
    AUTHORIZED_PREDICTORS,
    BINARY_COLS,
    CATEGORICAL_COLS,
    FORBIDDEN_COLUMNS,
    NUMERIC_COLS,
    NUMERIC_INCREMENTAL_COLS,
    assert_strictly_unsupervised,
    build_unsupervised_views,
    create_incremental_support_df,
    load_principal_cohort_unsupervised,
    run_stage1,
)


def test_load_principal_cohort_removes_churn_and_metadata():
    df, audit = load_principal_cohort_unsupervised()
    assert len(df) == 4976
    assert list(df.columns) == AUTHORIZED_PREDICTORS
    assert audit["churn_removed"] is True
    assert audit["churn_date_removed"] is True
    assert audit["excluded_new_customers"] == 14
    assert int(df.isna().sum().sum()) == 0

    for forbidden in FORBIDDEN_COLUMNS:
        assert forbidden not in df.columns
    assert not any("churn" in c.lower() for c in df.columns)
    assert not any(c.startswith("imputed_") for c in df.columns)


def test_assert_strictly_unsupervised_rejects_churn():
    df_bad = pd.DataFrame({"mensalidade_rs": [50.0, 90.0], "churn": [0, 1]})
    with pytest.raises(ValueError, match="VIOLAÇÃO NÃO-SUPERVISIONADA"):
        assert_strictly_unsupervised(df_bad)


def test_incremental_support_preserves_exact_total_and_non_negativity():
    df, _ = load_principal_cohort_unsupervised()
    df_inc = create_incremental_support_df(df)
    assert list(df_inc.columns) == NUMERIC_INCREMENTAL_COLS + CATEGORICAL_COLS + BINARY_COLS
    assert (df_inc["chamados_31_60d"] >= 0).all()
    assert (df_inc["chamados_61_90d"] >= 0).all()
    soma = df_inc["chamados_30d"] + df_inc["chamados_31_60d"] + df_inc["chamados_61_90d"]
    assert np.allclose(soma, df["chamados_90d"])


def test_unsupervised_views_scaling_and_kprototypes_schema():
    df, _ = load_principal_cohort_unsupervised()
    bundle = build_unsupervised_views(df, scaler_type="standard")

    # StandardScaler: média ~0, desvio padrão ~1
    num_std = bundle.views["numeric_scaled"]
    assert num_std.shape == (4976, 6)
    assert np.allclose(num_std.mean(axis=0), 0.0, atol=1e-10)
    assert np.allclose(num_std.std(axis=0, ddof=0), 1.0, atol=1e-10)

    # MinMaxScaler: [0, 1]
    num_mm = bundle.views["numeric_minmax"]
    assert np.allclose(num_mm.min(axis=0), 0.0, atol=1e-10)
    assert np.allclose(num_mm.max(axis=0), 1.0, atol=1e-10)

    # Visão mista codificada: 6 numéricas + 2 binárias + 3 tipos contrato + 3 formas pagamento = 14
    mixed_enc = bundle.views["mixed_encoded_zscore"]
    assert mixed_enc.shape == (4976, 14)

    # Visão nativa do K-Prototypes: 6 numéricas + 4 categóricas = 10
    kproto = bundle.views["kprototypes_native"]
    assert kproto.shape == (4976, 10)
    assert bundle.views["kprototypes_categorical_indices"] == [6, 7, 8, 9]
    for col in BINARY_COLS:
        assert set(kproto[col].unique()) == {"Sim", "Nao"}


def test_run_stage1_exports_clean_artifacts(tmp_path):
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    bundle = run_stage1(processed_dir=processed_dir, reports_dir=reports_dir)

    exported = pd.read_csv(processed_dir / "churn_unsupervised_base.csv")
    assert len(exported) == 4976
    assert_strictly_unsupervised(exported, context="exported_csv")
    assert (reports_dir / "tables" / "etapa1_estatisticas_numericas.csv").exists()
    assert (reports_dir / "tables" / "etapa1_distribuicao_categoricas.csv").exists()
    assert (reports_dir / "figures" / "etapa1_escalas_antes_depois.png").exists()
    assert (reports_dir / "figures" / "etapa1_correlacao_chamados.png").exists()
    assert bundle.audit["churn_removed"] is True
