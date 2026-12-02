"""Etapa 1: Carregamento auditado, remoção rigorosa do rótulo churn e preparação
das visões de dados para K-Means, K-Prototypes e DBSCAN.

Regras centrais (Especificação MP3 — Prof. Germano Vasconcelos):
1. O problema é estritamente NÃO-SUPERVISIONADO: a coluna `churn` e qualquer
   variável que vaze o rótulo (`data_ocorrencia_churn`) ou metadados/IDs são
   removidos antes de qualquer transformação ou modelagem.
2. A normalização dos atributos numéricos é ponto-chave para algoritmos
   baseados em distância (Slide 8 da especificação).
3. Partimos da coorte principal tratada no Miniprojeto 1 (4.976 clientes,
   sem valores ausentes nos 10 preditores autorizados).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

# ---------------------------------------------------------------------------
# Definição explícita do esquema de atributos
# ---------------------------------------------------------------------------
NUMERIC_COLS: list[str] = [
    "tempo_cliente_meses",
    "mensalidade_rs",
    "atrasos_6m",
    "chamados_30d",
    "chamados_60d",
    "chamados_90d",
]

NUMERIC_INCREMENTAL_COLS: list[str] = [
    "tempo_cliente_meses",
    "mensalidade_rs",
    "atrasos_6m",
    "chamados_30d",
    "chamados_31_60d",
    "chamados_61_90d",
]

CATEGORICAL_COLS: list[str] = [
    "tipo_contrato",
    "forma_pagamento",
]

BINARY_COLS: list[str] = [
    "fibra_optica",
    "debito_automatico",
]

AUTHORIZED_PREDICTORS: list[str] = NUMERIC_COLS + CATEGORICAL_COLS + BINARY_COLS
KPROTOTYPES_CAT_COLS: list[str] = CATEGORICAL_COLS + BINARY_COLS

# Colunas estritamente proibidas em qualquer matriz de clustering ou avaliação
FORBIDDEN_COLUMNS: set[str] = {
    "churn",
    "churn_60d",
    "data_ocorrencia_churn",
    "id_cliente",
    "data_corte",
    "data_aquisicao_cliente",
    "tempo_cliente_dias",
    "coorte",
    "status_suporte",
    "exposicao_completa_30d",
    "exposicao_completa_60d",
    "exposicao_completa_90d",
    "source_rows",
    "partition",
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_CSV = PROJECT_ROOT / "data" / "input" / "churn_imputed.csv"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass
class UnsupervisedDatasetBundle:
    """Agrupa a base não-supervisionada limpa e todas as visões derivadas."""

    raw_df: pd.DataFrame
    incremental_df: pd.DataFrame
    views: dict[str, Any]
    audit: dict[str, Any]


def assert_strictly_unsupervised(df: pd.DataFrame, context: str = "") -> None:
    """Valida que nenhuma coluna proibida (especialmente `churn`) existe no DataFrame."""
    cols = set(df.columns)
    leaked = sorted(c for c in cols if c in FORBIDDEN_COLUMNS or c.startswith("imputed_"))
    leaked_substring = sorted(c for c in cols if "churn" in c.lower())
    all_leaked = sorted(set(leaked + leaked_substring))
    if all_leaked:
        prefix = f"[{context}] " if context else ""
        raise ValueError(
            f"{prefix}VIOLAÇÃO NÃO-SUPERVISIONADA: colunas proibidas detectadas: {all_leaked}"
        )

    null_total = int(df.isna().sum().sum())
    if null_total > 0:
        prefix = f"[{context}] " if context else ""
        raise ValueError(f"{prefix}Valores ausentes inesperados detectados: {null_total}")


def load_principal_cohort_unsupervised(
    csv_path: Path | str = DEFAULT_INPUT_CSV,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carrega a saída imputada do MP1, filtra a coorte principal e remove rótulo/metadados."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Arquivo de entrada não encontrado: {csv_path}")

    df_full = pd.read_csv(csv_path)
    total_rows_input = int(len(df_full))
    cohort_counts = {str(k): int(v) for k, v in df_full["coorte"].value_counts(dropna=False).items()}

    # Filtragem da coorte principal (clientes com >= 60 dias de histórico no corte)
    df_principal = df_full.loc[df_full["coorte"] == "principal"].copy().reset_index(drop=True)
    removed_columns = [c for c in df_principal.columns if c not in AUTHORIZED_PREDICTORS]

    # Seleção restrita aos 10 preditores autorizados
    df_clean = df_principal[AUTHORIZED_PREDICTORS].copy()
    for col in NUMERIC_COLS:
        df_clean[col] = df_clean[col].astype(float)
    for col in BINARY_COLS:
        df_clean[col] = df_clean[col].astype(int)
    for col in CATEGORICAL_COLS:
        df_clean[col] = df_clean[col].astype(str).str.strip()

    assert_strictly_unsupervised(df_clean, context="load_principal_cohort_unsupervised")

    audit = {
        "input_file": str(csv_path),
        "total_rows_input": total_rows_input,
        "cohort_counts_input": cohort_counts,
        "selected_cohort": "principal",
        "rows_after_cohort_filter": int(len(df_clean)),
        "excluded_new_customers": int(total_rows_input - len(df_clean)),
        "authorized_predictors": AUTHORIZED_PREDICTORS,
        "numeric_columns": NUMERIC_COLS,
        "categorical_columns": CATEGORICAL_COLS,
        "binary_columns": BINARY_COLS,
        "removed_columns": removed_columns,
        "churn_removed": "churn" in removed_columns,
        "churn_date_removed": "data_ocorrencia_churn" in removed_columns,
        "nulls_in_clean_dataset": int(df_clean.isna().sum().sum()),
    }
    return df_clean, audit


def create_incremental_support_df(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Cria visão alternativa substituindo janelas acumuladas de suporte por incrementos disjuntos.

    Justificativa:
    `chamados_30d <= chamados_60d <= chamados_90d` são janelas aninhadas. Um chamado
    ocorrido nos últimos 30 dias entra simultaneamente nas três colunas, multiplicando
    seu peso na distância Euclidiana. Os incrementos disjuntos (0–30d, 31–60d e 61–90d)
    preservam 100% da informação eliminando essa contagem tripla.
    """
    assert_strictly_unsupervised(df_clean, context="create_incremental_support_df_in")
    df_inc = df_clean.copy()
    df_inc["chamados_31_60d"] = df_inc["chamados_60d"] - df_inc["chamados_30d"]
    df_inc["chamados_61_90d"] = df_inc["chamados_90d"] - df_inc["chamados_60d"]

    if (df_inc["chamados_31_60d"] < 0).any() or (df_inc["chamados_61_90d"] < 0).any():
        raise ValueError("Inconsistência temporal: incremento negativo nas janelas de chamados.")

    reconstructed_90d = df_inc["chamados_30d"] + df_inc["chamados_31_60d"] + df_inc["chamados_61_90d"]
    if not np.allclose(reconstructed_90d, df_inc["chamados_90d"]):
        raise ValueError("Soma dos incrementos não coincide com chamados_90d.")

    df_inc = df_inc[NUMERIC_INCREMENTAL_COLS + CATEGORICAL_COLS + BINARY_COLS].copy()
    assert_strictly_unsupervised(df_inc, context="create_incremental_support_df_out")
    return df_inc


def _make_scaler(scaler_type: str):
    if scaler_type == "standard":
        return StandardScaler()
    if scaler_type == "minmax":
        return MinMaxScaler()
    if scaler_type == "robust":
        return RobustScaler()
    raise ValueError(f"scaler_type inválido: {scaler_type}. Use 'standard', 'minmax' ou 'robust'.")


def build_unsupervised_views(
    df_clean: pd.DataFrame,
    scaler_type: str = "standard",
) -> UnsupervisedDatasetBundle:
    """Constrói todas as visões padronizadas necessárias aos 3 algoritmos de clustering."""
    assert_strictly_unsupervised(df_clean, context="build_unsupervised_views")
    df_inc = create_incremental_support_df(df_clean)

    # 1. Visão numérica padrão (6 colunas originais escalonadas)
    scaler_num = _make_scaler(scaler_type)
    num_scaled = pd.DataFrame(
        scaler_num.fit_transform(df_clean[NUMERIC_COLS]),
        columns=NUMERIC_COLS,
        index=df_clean.index,
    )

    # 2. Visão numérica com chamados incrementais disjuntos (6 colunas escalonadas)
    scaler_inc = _make_scaler(scaler_type)
    num_inc_scaled = pd.DataFrame(
        scaler_inc.fit_transform(df_inc[NUMERIC_INCREMENTAL_COLS]),
        columns=NUMERIC_INCREMENTAL_COLS,
        index=df_inc.index,
    )

    # 3. Visão numérica com MinMaxScaler [0, 1] (útil para comparação em escala [0,1] com dummies)
    scaler_minmax = MinMaxScaler()
    num_minmax = pd.DataFrame(
        scaler_minmax.fit_transform(df_clean[NUMERIC_COLS]),
        columns=NUMERIC_COLS,
        index=df_clean.index,
    )

    # 4. One-Hot Encoding para categóricas nominais (sem drop_first para simetria nas distâncias)
    ohe_cats = pd.get_dummies(
        df_clean[CATEGORICAL_COLS],
        prefix=CATEGORICAL_COLS,
        dtype=float,
    )
    bin_df = df_clean[BINARY_COLS].astype(float)

    # Visão mista codificada (numéricas Z-score + binárias/OHE em {0,1})
    mixed_encoded_zscore = pd.concat([num_scaled, bin_df, ohe_cats], axis=1)
    # Visão mista codificada com tudo em [0, 1] (numéricas MinMax + binárias/OHE em {0,1})
    mixed_encoded_minmax = pd.concat([num_minmax, bin_df, ohe_cats], axis=1)
    # Visão mista codificada incremental (numéricas incrementais Z-score + binárias/OHE em {0,1})
    mixed_encoded_inc_zscore = pd.concat([num_inc_scaled, bin_df, ohe_cats], axis=1)

    # 5. Visão mista NATIVA para K-Prototypes (numéricas escalonadas + categóricas/binárias como strings)
    cat_native = pd.DataFrame(index=df_clean.index)
    for col in CATEGORICAL_COLS:
        cat_native[col] = df_clean[col].astype(str)
    for col in BINARY_COLS:
        cat_native[col] = df_clean[col].map({0: "Nao", 1: "Sim"})

    kproto_df = pd.concat([num_scaled, cat_native], axis=1)
    kproto_inc_df = pd.concat([num_inc_scaled, cat_native], axis=1)
    kproto_cat_indices = list(range(len(NUMERIC_COLS), kproto_df.shape[1]))

    # Verificação de segurança em todas as matrizes geradas
    for name, view_df in [
        ("numeric_scaled", num_scaled),
        ("numeric_incremental_scaled", num_inc_scaled),
        ("numeric_minmax", num_minmax),
        ("mixed_encoded_zscore", mixed_encoded_zscore),
        ("mixed_encoded_minmax", mixed_encoded_minmax),
        ("mixed_encoded_inc_zscore", mixed_encoded_inc_zscore),
        ("kprototypes_native", kproto_df),
        ("kprototypes_incremental_native", kproto_inc_df),
    ]:
        assert_strictly_unsupervised(view_df, context=name)

    views = {
        "scaler_type": scaler_type,
        "numeric_scaled": num_scaled,
        "numeric_incremental_scaled": num_inc_scaled,
        "numeric_minmax": num_minmax,
        "mixed_encoded_zscore": mixed_encoded_zscore,
        "mixed_encoded_minmax": mixed_encoded_minmax,
        "mixed_encoded_inc_zscore": mixed_encoded_inc_zscore,
        "kprototypes_native": kproto_df,
        "kprototypes_incremental_native": kproto_inc_df,
        "kprototypes_categorical_indices": kproto_cat_indices,
        "kprototypes_categorical_columns": KPROTOTYPES_CAT_COLS,
    }
    return UnsupervisedDatasetBundle(
        raw_df=df_clean,
        incremental_df=df_inc,
        views=views,
        audit={},
    )


def compute_stage1_tables(
    df_clean: pd.DataFrame,
    df_inc: pd.DataFrame,
    num_scaled: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Calcula tabelas diagnósticas de escalas, distribuições categóricas e correlações."""
    # 1. Estatísticas numéricas antes e depois da padronização
    rows = []
    for col in NUMERIC_COLS:
        s_raw = df_clean[col]
        s_std = num_scaled[col]
        q1, q3 = s_raw.quantile(0.25), s_raw.quantile(0.75)
        rows.append(
            {
                "variavel": col,
                "min_original": round(float(s_raw.min()), 2),
                "q1_original": round(float(q1), 2),
                "mediana_original": round(float(s_raw.median()), 2),
                "media_original": round(float(s_raw.mean()), 2),
                "desvio_padrao_original": round(float(s_raw.std(ddof=0)), 2),
                "q3_original": round(float(q3), 2),
                "max_original": round(float(s_raw.max()), 2),
                "amplitude_original": round(float(s_raw.max() - s_raw.min()), 2),
                "assimetria_skew": round(float(s_raw.skew()), 3),
                "media_padronizada": round(float(s_std.mean()), 4),
                "desvio_padrao_padronizado": round(float(s_std.std(ddof=0)), 4),
            }
        )
    stats_num_df = pd.DataFrame(rows)

    # 2. Distribuição das variáveis categóricas e binárias
    cat_rows = []
    for col in CATEGORICAL_COLS + BINARY_COLS:
        vc = df_clean[col].value_counts()
        total = len(df_clean)
        for categoria, contagem in vc.items():
            label = str(categoria)
            if col in BINARY_COLS:
                label = "Sim (1)" if int(categoria) == 1 else "Não (0)"
            cat_rows.append(
                {
                    "variavel": col,
                    "tipo": "Binária" if col in BINARY_COLS else "Categórica",
                    "categoria": label,
                    "contagem": int(contagem),
                    "percentual": round(100.0 * int(contagem) / total, 2),
                }
            )
    stats_cat_df = pd.DataFrame(cat_rows)

    # 3. Matrizes de correlação (acumulada vs incremental)
    corr_cum = df_clean[NUMERIC_COLS].corr().round(3)
    corr_inc = df_inc[NUMERIC_INCREMENTAL_COLS].corr().round(3)

    return {
        "numeric_stats": stats_num_df,
        "categorical_stats": stats_cat_df,
        "corr_cumulative": corr_cum,
        "corr_incremental": corr_inc,
    }


def generate_stage1_figures(
    df_clean: pd.DataFrame,
    df_inc: pd.DataFrame,
    num_scaled: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Gera gráficos didáticos da Etapa 1: impacto da normalização e correlação dos chamados."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    generated: list[Path] = []

    # Figura 1: Escalas ANTES vs DEPOIS do StandardScaler
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    raw_melted = df_clean[NUMERIC_COLS].melt(var_name="Variável", value_name="Valor")
    sns.boxplot(
        data=raw_melted,
        y="Variável",
        x="Valor",
        ax=axes[0],
        color="#4C78A8",
        fliersize=2,
    )
    axes[0].set_title("Antes da Normalização (Escalas Originais)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Valor na unidade original (R$, meses, contagens)")
    axes[0].set_ylabel("")

    std_melted = num_scaled[NUMERIC_COLS].melt(var_name="Variável", value_name="Z-score")
    sns.boxplot(
        data=std_melted,
        y="Variável",
        x="Z-score",
        ax=axes[1],
        color="#54A24B",
        fliersize=2,
    )
    axes[1].axvline(0, color="#E45756", linestyle="--", linewidth=1.2, alpha=0.8)
    axes[1].set_title("Depois da Padronização (StandardScaler: média 0, DP 1)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Valor padronizado (desvios-padrão em relação à média)")
    axes[1].set_ylabel("")

    fig.suptitle(
        "Etapa 1 — Por que normalizar antes de calcular distâncias? (Coorte Principal, n = 4.976)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig1_path = figures_dir / "etapa1_escalas_antes_depois.png"
    fig.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig1_path)

    # Figura 2: Correlação nas janelas acumuladas vs incrementais disjuntas
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    corr_cum = df_clean[NUMERIC_COLS].corr()
    corr_inc = df_inc[NUMERIC_INCREMENTAL_COLS].corr()

    sns.heatmap(
        corr_cum,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        ax=axes[0],
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("Janelas Acumuladas Originais\n(chamados 30d <= 60d <= 90d)", fontsize=11, fontweight="bold")

    sns.heatmap(
        corr_inc,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        ax=axes[1],
        cbar_kws={"shrink": 0.8},
    )
    axes[1].set_title("Janelas Incrementais Disjuntas\n(0–30d, 31–60d e 61–90d)", fontsize=11, fontweight="bold")

    fig.suptitle(
        "Etapa 1 — Multicolinearidade nas Janelas de Chamados (Correlação de Pearson)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig2_path = figures_dir / "etapa1_correlacao_chamados.png"
    fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig2_path)

    return generated


def run_stage1(
    input_csv: Path | str = DEFAULT_INPUT_CSV,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
) -> UnsupervisedDatasetBundle:
    """Executa integralmente a Etapa 1: prepara dados, salva saídas auditadas e gera diagnósticos."""
    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"

    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_clean, audit = load_principal_cohort_unsupervised(input_csv)
    bundle = build_unsupervised_views(df_clean, scaler_type="standard")
    bundle.audit = audit

    # Salva base limpa estritamente não-supervisionada (sem churn nem metadados)
    base_out = processed_dir / "churn_unsupervised_base.csv"
    df_clean.to_csv(base_out, index=False)

    inc_out = processed_dir / "churn_unsupervised_incremental.csv"
    bundle.incremental_df.to_csv(inc_out, index=False)

    # Calcula e exporta tabelas diagnósticas
    tables = compute_stage1_tables(
        df_clean,
        bundle.incremental_df,
        bundle.views["numeric_scaled"],
    )
    tables["numeric_stats"].to_csv(tables_dir / "etapa1_estatisticas_numericas.csv", index=False)
    tables["categorical_stats"].to_csv(tables_dir / "etapa1_distribuicao_categoricas.csv", index=False)
    tables["corr_cumulative"].to_csv(tables_dir / "etapa1_correlacao_acumulada.csv")
    tables["corr_incremental"].to_csv(tables_dir / "etapa1_correlacao_incremental.csv")

    # Gera gráficos diagnósticos
    fig_paths = generate_stage1_figures(
        df_clean,
        bundle.incremental_df,
        bundle.views["numeric_scaled"],
        figures_dir,
    )

    # Registra formas das visões e auditoria em JSON
    audit["views_shapes"] = {
        "numeric_scaled": list(bundle.views["numeric_scaled"].shape),
        "numeric_incremental_scaled": list(bundle.views["numeric_incremental_scaled"].shape),
        "mixed_encoded_zscore": list(bundle.views["mixed_encoded_zscore"].shape),
        "mixed_encoded_minmax": list(bundle.views["mixed_encoded_minmax"].shape),
        "kprototypes_native": list(bundle.views["kprototypes_native"].shape),
    }
    def _safe_rel(path: Path) -> str:
        try:
            return str(path.relative_to(PROJECT_ROOT))
        except ValueError:
            return str(path)

    audit["kprototypes_categorical_indices"] = bundle.views["kprototypes_categorical_indices"]
    audit["generated_figures"] = [_safe_rel(p) for p in fig_paths]
    audit["exported_base_csv"] = _safe_rel(base_out)

    with open(processed_dir / "stage1_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    return bundle


if __name__ == "__main__":
    result = run_stage1()
    print("=== ETAPA 1 CONCLUÍDA ===")
    print(f"Linhas (coorte principal): {result.audit['rows_after_cohort_filter']}")
    print(f"Preditores autorizados ({len(result.audit['authorized_predictors'])}): {result.audit['authorized_predictors']}")
    print(f"Coluna 'churn' removida: {result.audit['churn_removed']}")
    print(f"Coluna 'data_ocorrencia_churn' removida: {result.audit['churn_date_removed']}")
    print(f"Nulos na base final: {result.audit['nulls_in_clean_dataset']}")
    print("Dimensões das visões preparadas:")
    for k, v in result.audit["views_shapes"].items():
        print(f"  - {k}: {v[0]} x {v[1]}")
