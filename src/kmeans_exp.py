"""Etapa 3: Experimentos sistemáticos com K-Means (Integrante 2).

Objetivos:
1. Varredura de k = 2..10 avaliando as 5 métricas obrigatórias (Elbow, Silhouette,
   Calinski-Harabasz, Davies-Bouldin e BIC) + votação pela maioria (Slide 7).
2. Variação paramétrica e de representação de dados:
   - Visão 1: Somente variáveis numéricas padronizadas (6 colunas, padrão clássico).
   - Visão 2: Numéricas com janelas incrementais disjuntas (6 colunas, removendo
     a contagem tripla de chamados identificada na Etapa 1).
   - Visão 3: Mista codificada (6 numéricas Z-score + 2 binárias + One-Hot = 14 cols).
   - Visão 4: Mista codificada em escala uniforme [0, 1] (MinMax + binárias/OHE).
   - Sensibilidade à inicialização (Slides 16–18 da aula): `k-means++` vs `random`,
     `n_init` = 1 vs 10 vs 20 e estabilidade entre 15 sementes (ARI par-a-par).
3. Cálculo de distâncias Intra-cluster (Within) e Inter-cluster (Between) e
   exportação dos rótulos, tabelas e gráficos diagnósticos.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from src.data_prep import (
    DEFAULT_INPUT_CSV,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPORTS_DIR,
    PROJECT_ROOT,
    assert_strictly_unsupervised,
    build_unsupervised_views,
    load_principal_cohort_unsupervised,
)
from src.metrics import (
    compute_gower_distance_matrix,
    compute_intra_inter_distances,
    evaluate_clustering_partition,
    vote_best_k,
)

K_RANGE_DEFAULT: list[int] = list(range(2, 11))


def sweep_kmeans_k(
    X: pd.DataFrame | np.ndarray,
    k_range: list[int] = K_RANGE_DEFAULT,
    init: str = "k-means++",
    n_init: int = 20,
    random_state: int = 42,
    view_name: str = "numeric_scaled",
) -> tuple[pd.DataFrame, dict[str, Any], dict[int, np.ndarray]]:
    """Executa K-Means para cada k em k_range e retorna tabela das 5 métricas + votação."""
    if isinstance(X, pd.DataFrame):
        assert_strictly_unsupervised(X, context=f"sweep_kmeans_k:{view_name}")
        X_arr = X.to_numpy(dtype=float)
    else:
        X_arr = np.asarray(X, dtype=float)

    rows: list[dict[str, Any]] = []
    labels_by_k: dict[int, np.ndarray] = {}

    for k in k_range:
        km = KMeans(
            n_clusters=k,
            init=init,
            n_init=n_init,
            max_iter=300,
            random_state=random_state,
        )
        labels = km.fit_predict(X_arr)
        labels_by_k[k] = labels

        ev = evaluate_clustering_partition(
            labels=labels,
            X=X_arr,
            inertia_or_cost=float(km.inertia_),
            exclude_noise=False,
        )
        ev["view"] = view_name
        ev["k"] = int(k)
        ev["n_iter"] = int(km.n_iter_)
        rows.append(ev)

    df_res = pd.DataFrame(rows)
    col_order = [
        "view",
        "k",
        "inertia_or_cost",
        "silhouette",
        "calinski_harabasz",
        "davies_bouldin",
        "bic",
        "intra_centroid_mean",
        "inter_centroid_mean",
        "inter_centroid_min",
        "ratio_centroid_inter_intra",
        "intra_pairwise_mean",
        "inter_pairwise_mean",
        "inter_pairwise_min_pair",
        "ratio_pairwise_inter_intra",
        "n_iter",
    ]
    df_res = df_res[col_order]
    voting = vote_best_k(df_res, k_col="k", cost_col="inertia_or_cost")
    return df_res, voting, labels_by_k


def evaluate_kmeans_initialization_sensitivity(
    X: pd.DataFrame | np.ndarray,
    k: int,
    seeds: list[int] | None = None,
) -> pd.DataFrame:
    """Testa o impacto da inicialização (Slides 16–18 da aula) variando init e n_init."""
    if isinstance(X, pd.DataFrame):
        assert_strictly_unsupervised(X, context="kmeans_init_sensitivity")
        X_arr = X.to_numpy(dtype=float)
    else:
        X_arr = np.asarray(X, dtype=float)

    if seeds is None:
        seeds = list(range(1, 16))  # 15 execuções independentes

    configs = [
        ("random", 1),
        ("random", 10),
        ("k-means++", 1),
        ("k-means++", 10),
        ("k-means++", 20),
    ]

    summary_rows: list[dict[str, Any]] = []
    for init_method, n_init in configs:
        inertias: list[float] = []
        sils: list[float] = []
        iters: list[int] = []
        label_runs: list[np.ndarray] = []

        for seed in seeds:
            km = KMeans(
                n_clusters=k,
                init=init_method,
                n_init=n_init,
                max_iter=300,
                random_state=seed,
            )
            labels = km.fit_predict(X_arr)
            inertias.append(float(km.inertia_))
            iters.append(int(km.n_iter_))
            label_runs.append(labels)
            ev = evaluate_clustering_partition(labels=labels, X=X_arr, inertia_or_cost=float(km.inertia_))
            sils.append(float(ev["silhouette"]))

        # Estabilidade: Adjusted Rand Index médio entre todos os pares de sementes
        ari_pairs = [
            adjusted_rand_score(a, b) for a, b in combinations(label_runs, 2)
        ]

        summary_rows.append(
            {
                "k": int(k),
                "init": init_method,
                "n_init": int(n_init),
                "n_seeds": len(seeds),
                "inertia_min": round(float(np.min(inertias)), 2),
                "inertia_mean": round(float(np.mean(inertias)), 2),
                "inertia_max": round(float(np.max(inertias)), 2),
                "inertia_std": round(float(np.std(inertias)), 3),
                "silhouette_mean": round(float(np.mean(sils)), 4),
                "silhouette_std": round(float(np.std(sils)), 4),
                "iter_mean": round(float(np.mean(iters)), 2),
                "ari_stability_mean": round(float(np.mean(ari_pairs)), 4),
                "ari_stability_min": round(float(np.min(ari_pairs)), 4),
            }
        )

    return pd.DataFrame(summary_rows)


def _plot_5metrics_panel(
    df_primary: pd.DataFrame,
    voting_primary: dict[str, Any],
    df_secondary: pd.DataFrame,
    voting_secondary: dict[str, Any],
    primary_label: str,
    secondary_label: str,
    out_path: Path,
) -> None:
    """Plota o painel das 5 métricas comparando visão padrão vs incremental (ou mista)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2))

    metric_specs = [
        (axes[0, 0], "inertia_or_cost", "1. Elbow (Inércia / SSE)", "Procurar o 'joelho'", "elbow"),
        (axes[0, 1], "silhouette", "2. Silhouette Score", "MAIOR é melhor", "silhouette"),
        (axes[0, 2], "calinski_harabasz", "3. Calinski-Harabasz", "MAIOR é melhor", "calinski_harabasz"),
        (axes[1, 0], "davies_bouldin", "4. Davies-Bouldin", "MENOR é melhor", "davies_bouldin"),
        (axes[1, 1], "bic", "5. BIC (Referência Mazzanti)", "MAIOR é melhor", "bic"),
    ]

    for ax, col, title, subtitle, vote_key in metric_specs:
        ax.plot(
            df_primary["k"],
            df_primary[col],
            marker="o",
            linewidth=2.2,
            color="#1F77B4",
            label=f"{primary_label} (voto k={voting_primary['votes_by_metric'][vote_key]})",
        )
        ax.plot(
            df_secondary["k"],
            df_secondary[col],
            marker="s",
            linestyle="--",
            linewidth=1.8,
            color="#FF7F0E",
            alpha=0.9,
            label=f"{secondary_label} (voto k={voting_secondary['votes_by_metric'][vote_key]})",
        )
        vk = voting_primary["votes_by_metric"][vote_key]
        vv = float(df_primary.loc[df_primary["k"] == vk, col].iloc[0])
        ax.scatter([vk], [vv], color="#D62728", s=90, zorder=6)
        ax.axvline(vk, color="#D62728", linestyle=":", linewidth=1.1, alpha=0.6)
        ax.set_title(f"{title}\n({subtitle})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Número de clusters (k)")
        ax.set_xticks(df_primary["k"].tolist())
        ax.legend(fontsize=8.3, loc="best")

    # 6º painel: quadro resumo da votação pela maioria
    ax_vote = axes[1, 2]
    ks = sorted(set(voting_primary["vote_counts"].keys()) | set(voting_secondary["vote_counts"].keys()))
    v1 = [voting_primary["vote_counts"].get(k, 0) for k in ks]
    v2 = [voting_secondary["vote_counts"].get(k, 0) for k in ks]
    x = np.arange(len(ks))
    w = 0.36
    b1 = ax_vote.bar(x - w / 2, v1, width=w, color="#1F77B4", label=primary_label)
    b2 = ax_vote.bar(x + w / 2, v2, width=w, color="#FF7F0E", label=secondary_label)
    ax_vote.bar_label(b1, padding=2, fontsize=9)
    ax_vote.bar_label(b2, padding=2, fontsize=9)
    ax_vote.set_xticks(x)
    ax_vote.set_xticklabels([f"k={k}" for k in ks])
    ax_vote.set_ylim(0, 5.8)
    ax_vote.set_ylabel("Número de votos (de 5 métricas)")
    ax_vote.set_title(
        f"6. Votação pela Maioria\nPadrão: k={voting_primary['majority_k']} | Incremental: k={voting_secondary['majority_k']}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_vote.legend(fontsize=8.3, loc="upper right")

    fig.suptitle(
        "Etapa 3 — K-Means: Escolha de k pelas 5 Métricas (Numéricas Padrão vs. Chamados Incrementais)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_parametric_variations(
    all_views_summary: pd.DataFrame,
    init_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plota comparação entre representações (visões) e sensibilidade à inicialização."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Painel 1: Silhouette por k em todas as 4 visões
    ax0 = axes[0]
    palette = {
        "numeric_scaled": "#1F77B4",
        "numeric_incremental_scaled": "#FF7F0E",
        "mixed_encoded_zscore": "#2CA02C",
        "mixed_encoded_minmax": "#9467BD",
    }
    labels_pt = {
        "numeric_scaled": "Numéricas Z-score (6 cols)",
        "numeric_incremental_scaled": "Numéricas Incrementais (6 cols)",
        "mixed_encoded_zscore": "Mistas OHE + Z-score (14 cols)",
        "mixed_encoded_minmax": "Mistas OHE + MinMax [0,1] (14 cols)",
    }
    for vname, grp in all_views_summary.groupby("view", sort=False):
        ax0.plot(
            grp["k"],
            grp["silhouette"],
            marker="o",
            linewidth=2.0,
            color=palette.get(vname, "#333333"),
            label=labels_pt.get(vname, vname),
        )
    ax0.set_title("Silhouette por Representação dos Dados\n(K-Means, k = 2..10)", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Número de clusters (k)")
    ax0.set_ylabel("Silhouette Score (Euclidiano)")
    ax0.set_xticks(sorted(all_views_summary["k"].unique()))
    ax0.legend(fontsize=8.2, loc="best")

    # Painel 2: Razão Inter/Intra por k nas 4 visões
    ax1 = axes[1]
    for vname, grp in all_views_summary.groupby("view", sort=False):
        ax1.plot(
            grp["k"],
            grp["ratio_pairwise_inter_intra"],
            marker="o",
            linewidth=2.0,
            color=palette.get(vname, "#333333"),
            label=labels_pt.get(vname, vname),
        )
    ax1.set_title("Razão Inter / Intra-cluster (Between / Within)\n(Quanto MAIOR, melhor separação)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Número de clusters (k)")
    ax1.set_ylabel("Razão Inter / Intra (par-a-par)")
    ax1.set_xticks(sorted(all_views_summary["k"].unique()))
    ax1.legend(fontsize=8.2, loc="best")

    # Painel 3: Estabilidade (ARI) e variabilidade da inércia por inicialização
    ax2 = axes[2]
    cfg_labels = [f"{r['init']}\n(n_init={r['n_init']})" for _, r in init_df.iterrows()]
    colors_bar = ["#E45756" if r["init"] == "random" else "#54A24B" for _, r in init_df.iterrows()]
    bars = ax2.bar(cfg_labels, init_df["ari_stability_mean"], color=colors_bar, alpha=0.9)
    ax2.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Estabilidade ARI médio (15 sementes)")
    ax2.set_title(
        f"Sensibilidade à Inicialização (k = {int(init_df['k'].iloc[0])})\nrandom vs. k-means++ (Slides 16–18)",
        fontsize=10.5,
        fontweight="bold",
    )

    fig.suptitle(
        "Etapa 3 — K-Means: Variação Paramétrica (Representação dos Dados e Inicialização)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_pca_clusters(
    X_arr: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    title_suffix: str,
    out_path: Path,
) -> None:
    """Projeta os clusters do K-Means em 2D via PCA e mostra tamanhos dos grupos."""
    sns.set_theme(style="whitegrid", context="notebook")
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_arr)
    C_2d = pca.transform(centroids)
    var_exp = pca.explained_variance_ratio_ * 100.0

    unique_lbls = np.unique(labels)
    k = len(unique_lbls)
    palette = sns.color_palette("tab10", k)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.5, 1.0]})

    ax0 = axes[0]
    for idx, lbl in enumerate(unique_lbls):
        mask = labels == lbl
        ax0.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            s=14,
            alpha=0.45,
            color=palette[idx],
            label=f"Cluster {lbl + 1} (n={int(mask.sum())})",
        )
    ax0.scatter(
        C_2d[:, 0],
        C_2d[:, 1],
        s=220,
        c="black",
        marker="X",
        edgecolors="white",
        linewidths=1.5,
        zorder=10,
        label="Centróides",
    )
    ax0.set_xlabel(f"PC1 ({var_exp[0]:.1f}% da variância)")
    ax0.set_ylabel(f"PC2 ({var_exp[1]:.1f}% da variância)")
    ax0.set_title(f"Projeção PCA 2D dos Clusters\n({title_suffix})", fontsize=11, fontweight="bold")
    ax0.legend(fontsize=8.5, loc="best")

    ax1 = axes[1]
    counts = [int(np.sum(labels == lbl)) for lbl in unique_lbls]
    pcts = [100.0 * c / len(labels) for c in counts]
    names = [f"Cluster {lbl + 1}" for lbl in unique_lbls]
    bars = ax1.bar(names, counts, color=palette)
    for bar, cnt, pct in zip(bars, counts, pcts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 35,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax1.set_ylim(0, max(counts) * 1.18)
    ax1.set_ylabel("Número de clientes")
    ax1.set_title("Distribuição de Tamanho dos Clusters", fontsize=11, fontweight="bold")

    fig.suptitle(
        f"Etapa 3 — K-Means Selecionado (k = {k}, n = {len(labels)})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_stage3_kmeans(
    input_csv: Path | str = DEFAULT_INPUT_CSV,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    k_range: list[int] = K_RANGE_DEFAULT,
) -> dict[str, Any]:
    """Executa integralmente a Etapa 3 (K-Means) e salva tabelas, rótulos e gráficos."""
    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_clean, _ = load_principal_cohort_unsupervised(input_csv)
    bundle = build_unsupervised_views(df_clean, scaler_type="standard")

    # 1. Varredura k = 2..10 nas 4 representações
    views_to_test = [
        "numeric_scaled",
        "numeric_incremental_scaled",
        "mixed_encoded_zscore",
        "mixed_encoded_minmax",
    ]
    sweep_dfs: dict[str, pd.DataFrame] = {}
    votings: dict[str, dict[str, Any]] = {}
    labels_maps: dict[str, dict[int, np.ndarray]] = {}

    for vname in views_to_test:
        df_v, vote_v, lbls_v = sweep_kmeans_k(
            bundle.views[vname],
            k_range=k_range,
            init="k-means++",
            n_init=20,
            random_state=42,
            view_name=vname,
        )
        sweep_dfs[vname] = df_v
        votings[vname] = vote_v
        labels_maps[vname] = lbls_v

    all_views_df = pd.concat(sweep_dfs.values(), ignore_index=True)
    all_views_df.to_csv(tables_dir / "etapa3_kmeans_metricas_todas_visoes.csv", index=False)
    sweep_dfs["numeric_scaled"].to_csv(tables_dir / "etapa3_kmeans_metricas_numericas.csv", index=False)

    # 2. Seleção principal do K-Means: visão numérica padrão no k eleito pela maioria
    best_k_num = int(votings["numeric_scaled"]["majority_k"])
    best_k_inc = int(votings["numeric_incremental_scaled"]["majority_k"])
    best_k_mix_z = int(votings["mixed_encoded_zscore"]["majority_k"])
    best_k_mix_mm = int(votings["mixed_encoded_minmax"]["majority_k"])

    # Treina modelo final determinístico na visão numérica padrão e na visão mista Z-score
    X_num_arr = bundle.views["numeric_scaled"].to_numpy(dtype=float)
    km_num = KMeans(n_clusters=best_k_num, init="k-means++", n_init=20, max_iter=300, random_state=42)
    labels_num = km_num.fit_predict(X_num_arr)

    X_mix_arr = bundle.views["mixed_encoded_zscore"].to_numpy(dtype=float)
    km_mix = KMeans(n_clusters=best_k_mix_z, init="k-means++", n_init=20, max_iter=300, random_state=42)
    labels_mix = km_mix.fit_predict(X_mix_arr)

    # Também guarda a versão k=3 (se majority_k != 3) para facilitar comparação direta multi-k
    X_inc_arr = bundle.views["numeric_incremental_scaled"].to_numpy(dtype=float)
    km_inc = KMeans(n_clusters=best_k_inc, init="k-means++", n_init=20, max_iter=300, random_state=42)
    labels_inc = km_inc.fit_predict(X_inc_arr)

    # 3. Sensibilidade à inicialização no k eleito (15 sementes)
    init_df = evaluate_kmeans_initialization_sensitivity(X_num_arr, k=best_k_num)
    init_df.to_csv(tables_dir / "etapa3_kmeans_sensibilidade_inicializacao.csv", index=False)

    # 4. Distâncias intra/inter detalhadas (Euclidiana + Gower mista comum!)
    dist_num_detail = compute_intra_inter_distances(labels_num, X=X_num_arr, exclude_noise=False)
    dist_mix_detail = compute_intra_inter_distances(labels_mix, X=X_mix_arr, exclude_noise=False)

    D_gower = compute_gower_distance_matrix(
        X_num=df_clean[["tempo_cliente_meses", "mensalidade_rs", "atrasos_6m", "chamados_30d", "chamados_60d", "chamados_90d"]],
        X_cat=df_clean[["tipo_contrato", "forma_pagamento", "fibra_optica", "debito_automatico"]],
    )
    gower_eval_num = evaluate_clustering_partition(labels_num, distance_matrix=D_gower, exclude_noise=False)
    gower_eval_mix = evaluate_clustering_partition(labels_mix, distance_matrix=D_gower, exclude_noise=False)

    pd.DataFrame(dist_num_detail["per_cluster_summary"]).to_csv(
        tables_dir / "etapa3_kmeans_resumo_por_cluster_numerico.csv", index=False
    )
    pd.DataFrame(dist_mix_detail["per_cluster_summary"]).to_csv(
        tables_dir / "etapa3_kmeans_resumo_por_cluster_misto.csv", index=False
    )

    # 5. Exporta rótulos dos clusters para uso nas Etapas 6 e 7
    labels_out_df = pd.DataFrame(
        {
            "kmeans_numeric_cluster": labels_num,
            "kmeans_incremental_cluster": labels_inc,
            "kmeans_mixed_zscore_cluster": labels_mix,
            "kmeans_numeric_k3_cluster": labels_maps["numeric_scaled"][3],
        }
    )
    labels_out_df.to_csv(processed_dir / "labels_kmeans.csv", index=False)

    # 6. Gera gráficos da Etapa 3
    fig1_path = figures_dir / "etapa3_kmeans_5metricas.png"
    _plot_5metrics_panel(
        sweep_dfs["numeric_scaled"],
        votings["numeric_scaled"],
        sweep_dfs["numeric_incremental_scaled"],
        votings["numeric_incremental_scaled"],
        primary_label="Numéricas padrão",
        secondary_label="Chamados incrementais",
        out_path=fig1_path,
    )

    fig2_path = figures_dir / "etapa3_kmeans_variacao_parametrica.png"
    _plot_parametric_variations(all_views_df, init_df, fig2_path)

    fig3_path = figures_dir / "etapa3_kmeans_pca_clusters.png"
    _plot_pca_clusters(
        X_num_arr,
        labels_num,
        km_num.cluster_centers_,
        title_suffix=f"Visão Numérica Padronizada, k={best_k_num} (voto da maioria)",
        out_path=fig3_path,
    )

    # 7. Resumo JSON estruturado
    summary = {
        "k_range": k_range,
        "votings_by_view": votings,
        "selected_numeric": {
            "view": "numeric_scaled",
            "k": best_k_num,
            "metrics_euclidean": sweep_dfs["numeric_scaled"]
            .loc[sweep_dfs["numeric_scaled"]["k"] == best_k_num]
            .iloc[0]
            .to_dict(),
            "metrics_gower_mixed": {
                "silhouette_gower": round(float(gower_eval_num["silhouette"]), 4),
                "intra_gower": round(float(gower_eval_num["intra_pairwise_mean"]), 4),
                "inter_gower": round(float(gower_eval_num["inter_pairwise_mean"]), 4),
                "ratio_gower": round(float(gower_eval_num["ratio_pairwise_inter_intra"]), 4),
            },
            "per_cluster": dist_num_detail["per_cluster_summary"],
        },
        "selected_mixed_zscore": {
            "view": "mixed_encoded_zscore",
            "k": best_k_mix_z,
            "metrics_euclidean": sweep_dfs["mixed_encoded_zscore"]
            .loc[sweep_dfs["mixed_encoded_zscore"]["k"] == best_k_mix_z]
            .iloc[0]
            .to_dict(),
            "metrics_gower_mixed": {
                "silhouette_gower": round(float(gower_eval_mix["silhouette"]), 4),
                "intra_gower": round(float(gower_eval_mix["intra_pairwise_mean"]), 4),
                "inter_gower": round(float(gower_eval_mix["inter_pairwise_mean"]), 4),
                "ratio_gower": round(float(gower_eval_mix["ratio_pairwise_inter_intra"]), 4),
            },
            "per_cluster": dist_mix_detail["per_cluster_summary"],
        },
        "selected_incremental": {
            "view": "numeric_incremental_scaled",
            "k": best_k_inc,
            "metrics_euclidean": sweep_dfs["numeric_incremental_scaled"]
            .loc[sweep_dfs["numeric_incremental_scaled"]["k"] == best_k_inc]
            .iloc[0]
            .to_dict(),
        },
        "selected_mixed_minmax_k": best_k_mix_mm,
        "ari_numeric_vs_incremental": round(float(adjusted_rand_score(labels_num, labels_inc)), 4),
        "ari_numeric_vs_mixed_zscore": round(float(adjusted_rand_score(labels_num, labels_mix)), 4),
        "init_sensitivity_summary": init_df.to_dict(orient="records"),
    }

    with open(processed_dir / "stage3_kmeans_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    res = run_stage3_kmeans()
    print("=== ETAPA 3 (K-MEANS) CONCLUÍDA ===")
    for vname, vote in res["votings_by_view"].items():
        print(f"\n[{vname}] votos={vote['votes_by_metric']} -> {vote['tie_resolution_note']}")
    print("\nResumo Numérico Selecionado:")
    print(json.dumps(res["selected_numeric"], indent=2, ensure_ascii=False))
    print("\nResumo Misto Z-score Selecionado:")
    print(json.dumps(res["selected_mixed_zscore"], indent=2, ensure_ascii=False))
    print("\nARI Numérico vs Incremental:", res["ari_numeric_vs_incremental"])
    print("ARI Numérico vs Misto Z-score:", res["ari_numeric_vs_mixed_zscore"])
