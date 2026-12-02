"""Etapa 6: Comparação consolidada (K-Means vs. K-Prototypes vs. DBSCAN) e
Perfilamento Exploratório dos Clusters (Integrante 5 — Parte A).

Objetivos:
1. Comparar os três paradigmas de clustering em uma régua justa e comum:
   - Distância mista de Gower (10 variáveis): Silhouette, Intra, Inter e Razão Inter/Intra.
   - Separação numérica ($R^2$ nas 6 numéricas) e separação categórica (V de Cramér médio).
   - Índices internos (Calinski-Harabasz, Davies-Bouldin) na representação mista padronizada.
   - Concordância entre partições (matriz Adjusted Rand Index — ARI).
2. Responder "perguntas" exploratórias sobre os clusters (Slides 7 e 11 da especificação):
   - Tabelas completas de perfil (médias, medianas, desvios-padrão e proporções categóricas).
   - Box plots das 6 variáveis numéricas por cluster (K-Prototypes e K-Means).
   - Heatmap de perfil padronizado (Z-score numérico + % categóricas) para leitura imediata.
   - Perfil comparativo dos clientes classificados como ruído/outliers (-1) pelo DBSCAN.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.data_prep import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    DEFAULT_INPUT_CSV,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPORTS_DIR,
    NUMERIC_COLS,
    assert_strictly_unsupervised,
    build_unsupervised_views,
    load_principal_cohort_unsupervised,
)
from src.kprototypes_exp import mean_categorical_cramers_v, numeric_variance_explained
from src.metrics import compute_gower_distance_matrix, evaluate_clustering_partition


def build_cluster_profile_table(
    df_clean: pd.DataFrame,
    labels: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    """Gera tabela descritiva completa (médias, medianas e proporções categóricas) por cluster."""
    assert_strictly_unsupervised(df_clean, context=f"profile:{model_name}")
    df = df_clean.copy()
    df["_cluster"] = labels
    total_n = len(df)

    unique_lbls = sorted(df["_cluster"].unique())
    rows: list[dict[str, Any]] = []

    for lbl in unique_lbls:
        sub = df[df["_cluster"] == lbl]
        n_c = len(sub)
        label_str = "Ruído (-1)" if int(lbl) == -1 else f"Cluster {int(lbl) + 1}"
        row: dict[str, Any] = {
            "modelo": model_name,
            "cluster_id": int(lbl),
            "cluster_nome": label_str,
            "n_clientes": int(n_c),
            "pct_base": round(100.0 * n_c / total_n, 2),
        }

        for col in NUMERIC_COLS:
            row[f"{col}_media"] = round(float(sub[col].mean()), 2)
            row[f"{col}_mediana"] = round(float(sub[col].median()), 2)
            row[f"{col}_dp"] = round(float(sub[col].std(ddof=0)), 2)

        for col in CATEGORICAL_COLS:
            vc = sub[col].value_counts(normalize=True) * 100.0
            top_cat = str(vc.index[0])
            row[f"{col}_moda"] = top_cat
            row[f"{col}_moda_pct"] = round(float(vc.iloc[0]), 1)
            for cat_val in sorted(df_clean[col].unique()):
                row[f"{col}_{cat_val}_pct"] = round(float(vc.get(cat_val, 0.0)), 1)

        for col in BINARY_COLS:
            row[f"{col}_sim_pct"] = round(100.0 * float(sub[col].mean()), 1)

        rows.append(row)

    return pd.DataFrame(rows)


def _plot_algorithm_comparison(
    comp_df: pd.DataFrame,
    ari_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Painel 2×2 comparando K-Means, K-Prototypes e DBSCAN em métricas comuns."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))

    short_names = comp_df["modelo_curto"].tolist()
    colors = ["#1F77B4", "#4C78A8", "#2CA02C", "#54A24B", "#E45756", "#F58518"][: len(short_names)]

    # 1. Silhouette Gower (mista justa)
    ax0 = axes[0, 0]
    vals0 = comp_df["silhouette_gower"].fillna(0.0)
    bars0 = ax0.bar(short_names, vals0, color=colors, alpha=0.9)
    for bar, v in zip(bars0, comp_df["silhouette_gower"]):
        txt = f"{v:.3f}" if pd.notna(v) else "N/A"
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            max(bar.get_height(), 0) + 0.008,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax0.set_ylim(0, max(vals0.max() * 1.25, 0.25))
    ax0.set_ylabel("Silhouette Misto (Gower)")
    ax0.set_title("1. Qualidade Mista Global — Silhouette (Gower)\n(Avalia simultaneamente as 10 variáveis)", fontsize=10.5, fontweight="bold")
    ax0.tick_params(axis="x", rotation=18)

    # 2. Razão Inter / Intra (Gower)
    ax1 = axes[0, 1]
    vals1 = comp_df["ratio_gower"].fillna(0.0)
    bars1 = ax1.bar(short_names, vals1, color=colors, alpha=0.9)
    for bar, v in zip(bars1, comp_df["ratio_gower"]):
        txt = f"{v:.3f}" if pd.notna(v) else "N/A"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            max(bar.get_height(), 0) + 0.02,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax1.axhline(1.0, color="#333333", linestyle="--", linewidth=1.0, alpha=0.7, label="Linha neutra (Inter = Intra)")
    ax1.set_ylim(0, max(vals1.max() * 1.22, 1.5))
    ax1.set_ylabel("Razão Inter / Intra (Gower)")
    ax1.set_title("2. Relação Between / Within (Distância de Gower)\n(Quanto MAIOR que 1, melhor separação)", fontsize=10.5, fontweight="bold")
    ax1.tick_params(axis="x", rotation=18)
    ax1.legend(fontsize=8.2, loc="upper left")

    # 3. Poder de Separação Numérico (R²) vs Categórico (V de Cramér médio)
    ax2 = axes[1, 0]
    x = np.arange(len(short_names))
    w = 0.36
    b_num = ax2.bar(x - w / 2, comp_df["numeric_r2"].fillna(0.0), width=w, color="#1F77B4", label="Separação Numérica (R²)")
    b_cat = ax2.bar(x + w / 2, comp_df["categorical_cramers_v_mean"].fillna(0.0), width=w, color="#E45756", label="Separação Categórica (V de Cramér)")
    ax2.bar_label(b_num, fmt="%.2f", padding=2, fontsize=8.2)
    ax2.bar_label(b_cat, fmt="%.2f", padding=2, fontsize=8.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=18)
    ax2.set_ylim(0, max(comp_df[["numeric_r2", "categorical_cramers_v_mean"]].max().max() * 1.25, 0.5))
    ax2.set_ylabel("Índice (0 a 1)")
    ax2.set_title("3. Equilíbrio Numérico vs. Categórico por Algoritmo\n(Mostra que variáveis cada algoritmo realmente separa)", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.5, loc="upper right")

    # 4. Matriz de Concordância ARI
    ax3 = axes[1, 1]
    sns.heatmap(
        ari_df,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        square=True,
        ax=ax3,
        cbar_kws={"shrink": 0.8},
    )
    ax3.set_title("4. Concordância entre Partições (Adjusted Rand Index)\n(1,0 = agrupamentos idênticos | 0,0 = independentes)", fontsize=10.5, fontweight="bold")
    ax3.tick_params(axis="x", rotation=25)
    ax3.tick_params(axis="y", rotation=0)

    fig.suptitle(
        "Etapa 6 — Comparação Consolidada: K-Means vs. K-Prototypes vs. DBSCAN (n = 4.976)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_numeric_boxplots(
    df_clean: pd.DataFrame,
    labels: np.ndarray,
    title: str,
    out_path: Path,
    exclude_noise: bool = False,
) -> None:
    """Gera grade 2×3 de box plots das 6 variáveis numéricas por cluster (Slide 11)."""
    sns.set_theme(style="whitegrid", context="notebook")
    df_plot = df_clean[NUMERIC_COLS].copy()
    if exclude_noise:
        mask = labels != -1
        df_plot = df_plot.loc[mask].copy()
        lbls_use = labels[mask]
    else:
        lbls_use = labels

    df_plot["Cluster"] = ["Ruído (-1)" if int(c) == -1 else f"C{int(c) + 1}" for c in lbls_use]
    order = sorted(
        df_plot["Cluster"].unique(),
        key=lambda s: (1, 0) if s == "Ruído (-1)" else (0, int(s[1:])),
    )
    palette = sns.color_palette("tab10", len(order))

    nice_names = {
        "tempo_cliente_meses": "Tempo de Cliente (meses)",
        "mensalidade_rs": "Mensalidade (R$)",
        "atrasos_6m": "Atrasos nos últimos 6 meses",
        "chamados_30d": "Chamados (30 dias)",
        "chamados_60d": "Chamados (60 dias)",
        "chamados_90d": "Chamados (90 dias)",
    }

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.8))
    for ax, col in zip(axes.flat, NUMERIC_COLS):
        sns.boxplot(
            data=df_plot,
            x="Cluster",
            y=col,
            hue="Cluster",
            order=order,
            hue_order=order,
            palette=palette,
            legend=False,
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 5},
            fliersize=2,
            ax=ax,
        )
        ax.set_title(nice_names[col], fontsize=10.8, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if len(order) > 5:
            ax.tick_params(axis="x", rotation=25)

    fig.suptitle(f"Etapa 6 — Box Plots das Variáveis Numéricas por Cluster: {title}", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_profile_heatmaps(
    df_clean: pd.DataFrame,
    num_scaled: pd.DataFrame,
    labels: np.ndarray,
    model_title: str,
    out_path: Path,
) -> None:
    """Plota heatmap de perfil numérico (Z-score médio) + heatmap categórico (%) por cluster."""
    sns.set_theme(style="white", context="notebook")
    cluster_names = [f"Cluster {int(c) + 1} (n={int(np.sum(labels == c))})" for c in sorted(np.unique(labels))]
    unique_lbls = sorted(np.unique(labels))

    # Matriz 1: Média Z-score das 6 numéricas por cluster
    num_df = num_scaled.copy()
    num_df["_c"] = labels
    z_means = num_df.groupby("_c")[NUMERIC_COLS].mean().loc[unique_lbls]
    z_means.index = cluster_names

    # Matriz 2: Proporções (%) das categorias e binárias por cluster
    raw_df = df_clean.copy()
    raw_df["_c"] = labels
    cat_cols_pct: dict[str, list[float]] = {}
    for col in CATEGORICAL_COLS:
        for val in sorted(df_clean[col].unique()):
            cat_cols_pct[f"{col}: {val}"] = [
                round(100.0 * float((raw_df.loc[raw_df["_c"] == c, col] == val).mean()), 1)
                for c in unique_lbls
            ]
    for col in BINARY_COLS:
        cat_cols_pct[f"{col}: Sim"] = [
            round(100.0 * float(raw_df.loc[raw_df["_c"] == c, col].mean()), 1)
            for c in unique_lbls
        ]
    cat_mat = pd.DataFrame(cat_cols_pct, index=cluster_names)

    fig, axes = plt.subplots(1, 2, figsize=(16.5, max(4.2, 0.9 * len(unique_lbls) + 2.5)))

    sns.heatmap(
        z_means,
        annot=True,
        fmt="+.2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.5,
        vmax=1.5,
        ax=axes[0],
        cbar_kws={"shrink": 0.85, "label": "Z-score médio"},
    )
    axes[0].set_title("Perfil Numérico Padronizado (Z-score)\n(+ acima da média geral | - abaixo da média geral)", fontsize=10.5, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].tick_params(axis="y", rotation=0)

    sns.heatmap(
        cat_mat,
        annot=True,
        fmt=".1f",
        cmap="YlGn",
        vmin=0,
        vmax=100,
        ax=axes[1],
        cbar_kws={"shrink": 0.85, "label": "Percentual no cluster (%)"},
    )
    axes[1].set_title("Perfil Categórico e Binário (%)\n(Concentração de contrato, pagamento, fibra e débito)", fontsize=10.5, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].tick_params(axis="y", rotation=0)

    fig.suptitle(
        f"Etapa 6 — Mapa de Calor de Perfis dos Clusters: {model_title}",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_dbscan_noise_profile(
    df_clean: pd.DataFrame,
    num_scaled: pd.DataFrame,
    dbscan_labels: np.ndarray,
    title_suffix: str,
    out_path: Path,
) -> None:
    """Compara numericamente os clientes agrupados vs. pontos de ruído (-1) do DBSCAN."""
    sns.set_theme(style="whitegrid", context="notebook")
    is_noise = dbscan_labels == -1
    if not is_noise.any() or is_noise.all():
        return

    df_z = num_scaled.copy()
    df_z["Grupo"] = np.where(is_noise, f"Ruído / Outliers (-1)\n(n={int(is_noise.sum())})", f"Clientes Densos\n(n={int((~is_noise).sum())})")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    # Painel 1: Média Z-score (Outliers vs Densos)
    means = df_z.groupby("Grupo")[NUMERIC_COLS].mean().T
    means.plot(kind="bar", ax=axes[0], color=["#4C78A8", "#E45756"], edgecolor="white")
    axes[0].axhline(0, color="#222222", linewidth=1.0)
    axes[0].set_title(f"Perfil Z-score: Clientes Densos vs. Outliers DBSCAN\n({title_suffix})", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Média padronizada (Z-score)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(fontsize=8.5, loc="best")

    # Painel 2: Boxplot comparativo de chamados_90d e mensalidade_rs
    raw_cmp = df_clean[["chamados_90d", "atrasos_6m"]].copy()
    raw_cmp["Grupo"] = np.where(is_noise, "Ruído (-1)", "Clusters Densos")
    melted = raw_cmp.melt(id_vars="Grupo", var_name="Variável", value_name="Valor")
    sns.boxplot(data=melted, x="Variável", y="Valor", hue="Grupo", palette=["#4C78A8", "#E45756"], ax=axes[1], fliersize=2)
    axes[1].set_title("Atributos Extremos nos Outliers Detectados\n(Chamados 90d e Atrasos 6m na escala original)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Contagem original")

    fig.suptitle("Etapa 6 — Quem são os Outliers (-1) Identificados pelo DBSCAN?", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_stage6_comparison_and_eda(
    input_csv: Path | str = DEFAULT_INPUT_CSV,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """Executa integralmente a Etapa 6: comparação justa + perfilamento exploratório."""
    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_clean, _ = load_principal_cohort_unsupervised(input_csv)
    bundle = build_unsupervised_views(df_clean, scaler_type="standard")
    X_num = bundle.views["numeric_scaled"].to_numpy(dtype=float)
    X_enc = bundle.views["mixed_encoded_zscore"].to_numpy(dtype=float)
    df_cat = bundle.views["kprototypes_native"].iloc[:, bundle.views["kprototypes_categorical_indices"]]

    D_gower = compute_gower_distance_matrix(
        X_num=df_clean[NUMERIC_COLS],
        X_cat=df_clean[CATEGORICAL_COLS + BINARY_COLS],
    )

    # Carrega rótulos salvos nas Etapas 3, 4 e 5
    lbl_km = pd.read_csv(processed_dir / "labels_kmeans.csv")
    lbl_kp = pd.read_csv(processed_dir / "labels_kprototypes.csv")
    lbl_db = pd.read_csv(processed_dir / "labels_dbscan.csv")

    with open(processed_dir / "stage3_kmeans_summary.json", encoding="utf-8") as f:
        s3 = json.load(f)
    with open(processed_dir / "stage4_kprototypes_summary.json", encoding="utf-8") as f:
        s4 = json.load(f)
    with open(processed_dir / "stage5_dbscan_summary.json", encoding="utf-8") as f:
        s5 = json.load(f)

    models_to_compare: list[tuple[str, str, np.ndarray, bool]] = [
        (
            f"K-Means Numérico (k={s3['selected_numeric']['k']})",
            f"KM Num (k={s3['selected_numeric']['k']})",
            lbl_km["kmeans_numeric_cluster"].to_numpy(dtype=int),
            False,
        ),
        (
            f"K-Means Misto OHE (k={s3['selected_mixed_zscore']['k']})",
            f"KM Misto (k={s3['selected_mixed_zscore']['k']})",
            lbl_km["kmeans_mixed_zscore_cluster"].to_numpy(dtype=int),
            False,
        ),
        (
            f"K-Prototypes Selecionado (k={s4['selected_model']['k']}, γ={s4['selected_model']['gamma']})",
            f"K-Proto (k={s4['selected_model']['k']}, γ={s4['selected_model']['gamma']})",
            lbl_kp["kprototypes_cluster"].to_numpy(dtype=int),
            False,
        ),
        (
            f"K-Prototypes Aula (k={s4['selected_model']['k']}, γ=1.0)",
            f"K-Proto (γ=1.0)",
            lbl_kp["kprototypes_gamma1_cluster"].to_numpy(dtype=int),
            False,
        ),
        (
            f"DBSCAN Misto Gower (eps={s5['selected_gower']['metrics']['eps']}, minPts={int(s5['selected_gower']['metrics']['min_samples'])})",
            "DBSCAN Gower",
            lbl_db["dbscan_gower_cluster"].to_numpy(dtype=int),
            True,
        ),
        (
            f"DBSCAN Numérico 6D (eps={s5['selected_numeric_6d']['metrics']['eps']}, minPts={int(s5['selected_numeric_6d']['metrics']['min_samples'])})",
            "DBSCAN Num 6D",
            lbl_db["dbscan_numeric_cluster"].to_numpy(dtype=int),
            True,
        ),
    ]

    comp_rows: list[dict[str, Any]] = []
    for full_name, short_name, lbls, has_noise in models_to_compare:
        ev_gower = evaluate_clustering_partition(
            labels=lbls, X=X_enc, distance_matrix=D_gower, exclude_noise=has_noise
        )
        ev_num = evaluate_clustering_partition(
            labels=lbls, X=X_num, exclude_noise=has_noise
        )
        valid_mask = lbls != -1 if has_noise else np.ones(len(lbls), dtype=bool)
        if np.sum(valid_mask) > 0 and len(np.unique(lbls[valid_mask])) >= 2:
            r2_num = numeric_variance_explained(X_num[valid_mask], lbls[valid_mask])
            mean_cv, _ = mean_categorical_cramers_v(df_cat.loc[valid_mask], lbls[valid_mask])
            counts = pd.Series(lbls[valid_mask]).value_counts()
            min_pct = round(100.0 * float(counts.min()) / len(lbls), 2)
            max_pct = round(100.0 * float(counts.max()) / len(lbls), 2)
        else:
            r2_num = 0.0
            mean_cv = 0.0
            counts = pd.Series(lbls[valid_mask]).value_counts() if np.sum(valid_mask) > 0 else pd.Series([0])
            min_pct = round(100.0 * float(counts.min()) / len(lbls), 2)
            max_pct = round(100.0 * float(counts.max()) / len(lbls), 2)

        comp_rows.append(
            {
                "modelo": full_name,
                "modelo_curto": short_name,
                "n_clusters": int(ev_gower["n_clusters"]),
                "noise_pct": float(ev_gower["noise_pct"]),
                "min_cluster_pct": min_pct,
                "max_cluster_pct": max_pct,
                "silhouette_gower": round(float(ev_gower["silhouette"]), 4) if np.isfinite(ev_gower["silhouette"]) else np.nan,
                "intra_gower": round(float(ev_gower["intra_pairwise_mean"]), 4) if np.isfinite(ev_gower["intra_pairwise_mean"]) else np.nan,
                "inter_gower": round(float(ev_gower["inter_pairwise_mean"]), 4) if np.isfinite(ev_gower["inter_pairwise_mean"]) else np.nan,
                "ratio_gower": round(float(ev_gower["ratio_pairwise_inter_intra"]), 4) if np.isfinite(ev_gower["ratio_pairwise_inter_intra"]) else np.nan,
                "silhouette_numeric_6d": round(float(ev_num["silhouette"]), 4) if np.isfinite(ev_num["silhouette"]) else np.nan,
                "calinski_harabasz_mixed": round(float(ev_gower["calinski_harabasz"]), 2) if np.isfinite(ev_gower["calinski_harabasz"]) else np.nan,
                "davies_bouldin_mixed": round(float(ev_gower["davies_bouldin"]), 4) if np.isfinite(ev_gower["davies_bouldin"]) else np.nan,
                "numeric_r2": round(r2_num, 4),
                "categorical_cramers_v_mean": round(mean_cv, 4),
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(tables_dir / "etapa6_comparacao_algoritmos.csv", index=False)

    # Matriz de concordância ARI e NMI entre modelos
    short_names = [m[1] for m in models_to_compare]
    n_m = len(models_to_compare)
    ari_mat = np.zeros((n_m, n_m), dtype=float)
    nmi_mat = np.zeros((n_m, n_m), dtype=float)
    for i in range(n_m):
        for j in range(n_m):
            ari_mat[i, j] = round(float(adjusted_rand_score(models_to_compare[i][2], models_to_compare[j][2])), 4)
            nmi_mat[i, j] = round(float(normalized_mutual_info_score(models_to_compare[i][2], models_to_compare[j][2])), 4)

    ari_df = pd.DataFrame(ari_mat, index=short_names, columns=short_names)
    nmi_df = pd.DataFrame(nmi_mat, index=short_names, columns=short_names)
    ari_df.to_csv(tables_dir / "etapa6_concordancia_ari.csv")
    nmi_df.to_csv(tables_dir / "etapa6_concordancia_nmi.csv")

    # Tabelas detalhadas de perfil por cluster
    prof_kp = build_cluster_profile_table(df_clean, lbl_kp["kprototypes_cluster"].to_numpy(int), "K-Prototypes")
    prof_km = build_cluster_profile_table(df_clean, lbl_km["kmeans_numeric_cluster"].to_numpy(int), "K-Means Numérico")
    prof_db_gower = build_cluster_profile_table(df_clean, lbl_db["dbscan_gower_cluster"].to_numpy(int), "DBSCAN Misto Gower")
    prof_db_num = build_cluster_profile_table(df_clean, lbl_db["dbscan_numeric_outliers_cluster"].to_numpy(int), "DBSCAN Outliers 6D")

    prof_kp.to_csv(tables_dir / "etapa6_perfil_kprototypes.csv", index=False)
    prof_km.to_csv(tables_dir / "etapa6_perfil_kmeans.csv", index=False)
    prof_db_gower.to_csv(tables_dir / "etapa6_perfil_dbscan_gower.csv", index=False)
    prof_db_num.to_csv(tables_dir / "etapa6_perfil_dbscan_outliers_6d.csv", index=False)

    # Figuras consolidadas da Etapa 6
    _plot_algorithm_comparison(comp_df, ari_df, figures_dir / "etapa6_comparacao_algoritmos.png")
    _plot_numeric_boxplots(
        df_clean,
        lbl_kp["kprototypes_cluster"].to_numpy(int),
        title=f"K-Prototypes (k={s4['selected_model']['k']}, γ={s4['selected_model']['gamma']})",
        out_path=figures_dir / "etapa6_boxplots_kprototypes.png",
    )
    _plot_numeric_boxplots(
        df_clean,
        lbl_km["kmeans_numeric_cluster"].to_numpy(int),
        title=f"K-Means Numérico (k={s3['selected_numeric']['k']})",
        out_path=figures_dir / "etapa6_boxplots_kmeans.png",
    )
    _plot_profile_heatmaps(
        df_clean,
        bundle.views["numeric_scaled"],
        lbl_kp["kprototypes_cluster"].to_numpy(int),
        model_title=f"K-Prototypes (k={s4['selected_model']['k']}, γ={s4['selected_model']['gamma']})",
        out_path=figures_dir / "etapa6_heatmap_perfis_kprototypes.png",
    )
    _plot_profile_heatmaps(
        df_clean,
        bundle.views["numeric_scaled"],
        lbl_km["kmeans_numeric_cluster"].to_numpy(int),
        model_title=f"K-Means Numérico (k={s3['selected_numeric']['k']})",
        out_path=figures_dir / "etapa6_heatmap_perfis_kmeans.png",
    )
    _plot_dbscan_noise_profile(
        df_clean,
        bundle.views["numeric_scaled"],
        lbl_db["dbscan_numeric_outliers_cluster"].to_numpy(int),
        title_suffix="DBSCAN Numérico 6D (detector de outliers)",
        out_path=figures_dir / "etapa6_dbscan_ruido_vs_denso.png",
    )

    summary = {
        "comparison_table": comp_df.where(pd.notna(comp_df), None).to_dict(orient="records"),
        "ari_matrix": ari_df.to_dict(),
        "profile_kprototypes": prof_kp.to_dict(orient="records"),
        "profile_kmeans": prof_km.to_dict(orient="records"),
        "profile_dbscan_gower_top": prof_db_gower.head(10).to_dict(orient="records"),
        "profile_dbscan_outliers_6d": prof_db_num.to_dict(orient="records"),
    }
    with open(processed_dir / "stage6_comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    res = run_stage6_comparison_and_eda()
    print("=== ETAPA 6 (COMPARAÇÃO & PERFILAMENTO EDA) CONCLUÍDA ===")
    print(pd.DataFrame(res["comparison_table"])[
        ["modelo_curto", "n_clusters", "noise_pct", "silhouette_gower", "ratio_gower", "numeric_r2", "categorical_cramers_v_mean"]
    ].to_string(index=False))
