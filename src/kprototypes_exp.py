"""Etapa 4: Experimentos sistemáticos com K-Prototypes para dados mistos (Integrante 3).

Objetivos:
1. Aplicar `KPrototypes` (`kmodes`) diretamente sobre os dados mistos nativos
   (6 variáveis numéricas padronizadas + 4 atributos categóricos/binários nativos:
   `tipo_contrato`, `forma_pagamento`, `fibra_optica`, `debito_automatico`).
2. Varredura de k = 2..10 avaliando todas as 5 métricas:
   - Elbow sobre o custo misto do K-Prototypes (`kp.cost_`);
   - Silhouette sobre a matriz de distância mista de Gower (e também sobre a
     dissimilaridade exata do K-Prototypes);
   - Calinski-Harabasz, Davies-Bouldin e BIC sobre a representação mista
     padronizada (`mixed_encoded_zscore`), permitindo votação completa de 5 métricas.
3. Estudo paramétrico aprofundado de `gamma` (Slides 35–36 da aula e Huang, 1997):
   - Variação de gamma em [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], contrastando
     o padrão da biblioteca (`gamma = 0.5 * DP_médio = 0.5`) e a heurística da aula
     (`gamma = DP_médio = 1.0`).
   - Medição quantitativa do trade-off: poder de separação numérica ($R^2$ numérico)
     vs. poder de separação categórica (V de Cramér médio nas 4 categóricas).
   - Comparação de inicializações (`Cao` vs `Huang`) e visão acumulada vs incremental.
4. Cálculo de distâncias Intra-cluster e Inter-cluster na métrica mista (Gower e K-Prototypes).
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
from kmodes.kprototypes import KPrototypes
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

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
from src.metrics import (
    compute_gower_distance_matrix,
    compute_intra_inter_distances,
    compute_kprototypes_distance_matrix,
    evaluate_clustering_partition,
    vote_best_k,
)

K_RANGE_DEFAULT: list[int] = list(range(2, 11))
GAMMA_GRID_DEFAULT: list[float] = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def cramers_v(series_a: pd.Series | np.ndarray, series_b: pd.Series | np.ndarray) -> float:
    """Calcula o V de Cramér (0 a 1) medindo associação entre duas variáveis categóricas."""
    ct = pd.crosstab(series_a, series_b)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    chi2, _, _, _ = chi2_contingency(ct)
    n = ct.to_numpy().sum()
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    if n == 0 or min_dim == 0:
        return 0.0
    return float(np.sqrt(max(chi2, 0.0) / (n * min_dim)))


def numeric_variance_explained(X_num: np.ndarray, labels: np.ndarray) -> float:
    """Fração da variância total numérica explicada pelos clusters (R² = 1 - SSE/TSS)."""
    X_arr = np.asarray(X_num, dtype=float)
    grand_mean = np.mean(X_arr, axis=0)
    tss = float(np.sum((X_arr - grand_mean) ** 2))
    if tss <= 0:
        return 0.0
    sse = 0.0
    for lbl in np.unique(labels):
        pts = X_arr[labels == lbl]
        c = np.mean(pts, axis=0)
        sse += float(np.sum((pts - c) ** 2))
    return float(1.0 - sse / tss)


def mean_categorical_cramers_v(df_cat: pd.DataFrame, labels: np.ndarray) -> tuple[float, dict[str, float]]:
    """Calcula V de Cramér médio (e por coluna) entre os clusters e as colunas categóricas."""
    by_col = {col: round(cramers_v(labels, df_cat[col]), 4) for col in df_cat.columns}
    mean_v = float(np.mean(list(by_col.values()))) if by_col else 0.0
    return mean_v, by_col


def sweep_kprototypes_k(
    kproto_df: pd.DataFrame,
    cat_indices: list[int],
    X_eval_encoded: pd.DataFrame | np.ndarray,
    D_gower: np.ndarray,
    df_cat_raw: pd.DataFrame,
    k_range: list[int] = K_RANGE_DEFAULT,
    gamma: float | None = None,
    init: str = "Cao",
    n_init: int = 5,
    max_iter: int = 50,
    random_state: int = 42,
    view_name: str = "kprototypes_native",
) -> tuple[pd.DataFrame, dict[str, Any], dict[int, np.ndarray], dict[int, float]]:
    """Executa K-Prototypes para k em k_range e computa as 5 métricas + Intra/Inter Gower."""
    assert_strictly_unsupervised(kproto_df, context=f"sweep_kprototypes_k:{view_name}")
    X_mixed_arr = kproto_df.to_numpy(dtype=object)
    X_num_arr = kproto_df.iloc[:, : cat_indices[0]].to_numpy(dtype=float)
    X_enc_arr = (
        X_eval_encoded.to_numpy(dtype=float)
        if isinstance(X_eval_encoded, pd.DataFrame)
        else np.asarray(X_eval_encoded, dtype=float)
    )

    rows: list[dict[str, Any]] = []
    labels_by_k: dict[int, np.ndarray] = {}
    gammas_used: dict[int, float] = {}

    for k in k_range:
        kp = KPrototypes(
            n_clusters=k,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            gamma=gamma,
            random_state=random_state,
            n_jobs=1,
            verbose=0,
        )
        labels = kp.fit_predict(X_mixed_arr, categorical=cat_indices)
        labels_by_k[k] = labels
        used_gamma = float(kp.gamma)
        gammas_used[k] = used_gamma

        # Avaliação combinada: Silhouette e Intra/Inter na distância de Gower (mista justa),
        # CH, DB e BIC na representação mista codificada padronizada, e Elbow no custo K-Prototypes.
        ev = evaluate_clustering_partition(
            labels=labels,
            X=X_enc_arr,
            inertia_or_cost=float(kp.cost_),
            distance_matrix=D_gower,
            exclude_noise=False,
        )

        # Silhouette na dissimilaridade exata do K-Prototypes (apenas quando view principal)
        if view_name == "kprototypes_native":
            D_kp = compute_kprototypes_distance_matrix(X_num_arr, df_cat_raw, gamma=used_gamma, sqrt_metric=True)
            sil_kp = float(silhouette_score(D_kp, labels, metric="precomputed"))
        else:
            sil_kp = float("nan")

        r2_num = numeric_variance_explained(X_num_arr, labels)
        mean_cv, _ = mean_categorical_cramers_v(df_cat_raw, labels)

        ev["view"] = view_name
        ev["k"] = int(k)
        ev["gamma_used"] = round(used_gamma, 4)
        ev["silhouette_kp_metric"] = sil_kp
        ev["numeric_r2"] = round(r2_num, 4)
        ev["categorical_cramers_v_mean"] = round(mean_cv, 4)
        ev["n_iter"] = int(kp.n_iter_)
        rows.append(ev)
        print(f"  [{view_name}] k={k}: cost={kp.cost_:.1f}, sil_gower={ev['silhouette']:.4f}, ch={ev['calinski_harabasz']:.1f}", flush=True)

    df_res = pd.DataFrame(rows)
    col_order = [
        "view",
        "k",
        "gamma_used",
        "inertia_or_cost",
        "silhouette",
        "silhouette_kp_metric",
        "calinski_harabasz",
        "davies_bouldin",
        "bic",
        "intra_pairwise_mean",
        "inter_pairwise_mean",
        "inter_pairwise_min_pair",
        "ratio_pairwise_inter_intra",
        "numeric_r2",
        "categorical_cramers_v_mean",
        "n_iter",
    ]
    df_res = df_res[col_order]
    voting = vote_best_k(df_res, k_col="k", cost_col="inertia_or_cost")
    return df_res, voting, labels_by_k, gammas_used


def evaluate_kprototypes_gamma_and_init(
    kproto_df: pd.DataFrame,
    cat_indices: list[int],
    X_eval_encoded: pd.DataFrame | np.ndarray,
    D_gower: np.ndarray,
    df_cat_raw: pd.DataFrame,
    k: int,
    gamma_grid: list[float] = GAMMA_GRID_DEFAULT,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[float, np.ndarray]]:
    """Estuda o impacto de `gamma` (Slides 35–36) e compara inicializações `Cao` vs `Huang`."""
    assert_strictly_unsupervised(kproto_df, context="kprototypes_gamma_study")
    X_mixed_arr = kproto_df.to_numpy(dtype=object)
    X_num_arr = kproto_df.iloc[:, : cat_indices[0]].to_numpy(dtype=float)
    X_enc_arr = (
        X_eval_encoded.to_numpy(dtype=float)
        if isinstance(X_eval_encoded, pd.DataFrame)
        else np.asarray(X_eval_encoded, dtype=float)
    )

    gamma_rows: list[dict[str, Any]] = []
    labels_by_gamma: dict[float, np.ndarray] = {}

    for g in gamma_grid:
        kp = KPrototypes(
            n_clusters=k,
            init="Cao",
            n_init=3,
            max_iter=40,
            gamma=float(g),
            random_state=random_state,
            n_jobs=1,
            verbose=0,
        )
        labels = kp.fit_predict(X_mixed_arr, categorical=cat_indices)
        labels_by_gamma[float(g)] = labels

        ev = evaluate_clustering_partition(
            labels=labels,
            X=X_enc_arr,
            inertia_or_cost=float(kp.cost_),
            distance_matrix=D_gower,
            exclude_noise=False,
        )
        r2_num = numeric_variance_explained(X_num_arr, labels)
        mean_cv, cv_by_col = mean_categorical_cramers_v(df_cat_raw, labels)

        counts = np.bincount(labels, minlength=k)
        min_pct = 100.0 * float(np.min(counts)) / len(labels)
        max_pct = 100.0 * float(np.max(counts)) / len(labels)

        gamma_rows.append(
            {
                "k": int(k),
                "gamma": float(g),
                "cost": round(float(kp.cost_), 2),
                "silhouette_gower": round(float(ev["silhouette"]), 4),
                "calinski_harabasz": round(float(ev["calinski_harabasz"]), 2),
                "davies_bouldin": round(float(ev["davies_bouldin"]), 4),
                "intra_gower": round(float(ev["intra_pairwise_mean"]), 4),
                "inter_gower": round(float(ev["inter_pairwise_mean"]), 4),
                "ratio_gower": round(float(ev["ratio_pairwise_inter_intra"]), 4),
                "numeric_r2": round(r2_num, 4),
                "categorical_cramers_v_mean": round(mean_cv, 4),
                "cv_tipo_contrato": cv_by_col.get("tipo_contrato", 0.0),
                "cv_forma_pagamento": cv_by_col.get("forma_pagamento", 0.0),
                "cv_fibra_optica": cv_by_col.get("fibra_optica", 0.0),
                "cv_debito_automatico": cv_by_col.get("debito_automatico", 0.0),
                "min_cluster_pct": round(min_pct, 2),
                "max_cluster_pct": round(max_pct, 2),
            }
        )
        print(f"  [gamma={g}] sil_gower={ev['silhouette']:.4f}, r2={r2_num:.3f}, cramers_v={mean_cv:.3f}", flush=True)

    gamma_df = pd.DataFrame(gamma_rows)

    # Estabilidade de inicialização: Cao vs Huang (5 sementes com n_init=1 para medir sensibilidade real)
    init_rows: list[dict[str, Any]] = []
    seeds = [1, 7, 19, 42, 99]
    for init_method in ["Cao", "Huang"]:
        for g_ref in [0.5, 1.0]:
            costs = []
            sils = []
            runs = []
            for seed in seeds:
                kp = KPrototypes(
                    n_clusters=k,
                    init=init_method,
                    n_init=1,
                    max_iter=40,
                    gamma=g_ref,
                    random_state=seed,
                    n_jobs=1,
                    verbose=0,
                )
                lbls = kp.fit_predict(X_mixed_arr, categorical=cat_indices)
                costs.append(float(kp.cost_))
                runs.append(lbls)
                sils.append(float(silhouette_score(D_gower, lbls, metric="precomputed")))

            ari_pairs = [adjusted_rand_score(a, b) for a, b in combinations(runs, 2)]
            init_rows.append(
                {
                    "k": int(k),
                    "init": init_method,
                    "gamma": g_ref,
                    "n_seeds": len(seeds),
                    "cost_mean": round(float(np.mean(costs)), 2),
                    "cost_std": round(float(np.std(costs)), 2),
                    "silhouette_gower_mean": round(float(np.mean(sils)), 4),
                    "ari_stability_mean": round(float(np.mean(ari_pairs)), 4),
                    "ari_stability_min": round(float(np.min(ari_pairs)), 4),
                }
            )
    init_df = pd.DataFrame(init_rows)
    return gamma_df, init_df, labels_by_gamma


def _plot_kp_5metrics(
    df_std: pd.DataFrame,
    vote_std: dict[str, Any],
    df_inc: pd.DataFrame,
    vote_inc: dict[str, Any],
    out_path: Path,
) -> None:
    """Painel das 5 métricas para K-Prototypes (janelas padrão vs incrementais)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2))

    specs = [
        (axes[0, 0], "inertia_or_cost", "1. Elbow (Custo Misto K-Prototypes)", "Procurar o 'joelho'", "elbow"),
        (axes[0, 1], "silhouette", "2. Silhouette (Distância Mista Gower)", "MAIOR é melhor", "silhouette"),
        (axes[0, 2], "calinski_harabasz", "3. Calinski-Harabasz (Base Mista)", "MAIOR é melhor", "calinski_harabasz"),
        (axes[1, 0], "davies_bouldin", "4. Davies-Bouldin (Base Mista)", "MENOR é melhor", "davies_bouldin"),
        (axes[1, 1], "bic", "5. BIC (Base Mista — Ref. Mazzanti)", "MAIOR é melhor", "bic"),
    ]

    for ax, col, title, subtitle, vkey in specs:
        ax.plot(
            df_std["k"],
            df_std[col],
            marker="o",
            linewidth=2.2,
            color="#2CA02C",
            label=f"Mista padrão (voto k={vote_std['votes_by_metric'][vkey]})",
        )
        ax.plot(
            df_inc["k"],
            df_inc[col],
            marker="s",
            linestyle="--",
            linewidth=1.8,
            color="#9467BD",
            alpha=0.9,
            label=f"Mista incremental (voto k={vote_inc['votes_by_metric'][vkey]})",
        )
        vk = vote_std["votes_by_metric"][vkey]
        vv = float(df_std.loc[df_std["k"] == vk, col].iloc[0])
        ax.scatter([vk], [vv], color="#D62728", s=90, zorder=6)
        ax.axvline(vk, color="#D62728", linestyle=":", linewidth=1.1, alpha=0.6)
        ax.set_title(f"{title}\n({subtitle})", fontsize=10.3, fontweight="bold")
        ax.set_xlabel("Número de clusters (k)")
        ax.set_xticks(df_std["k"].tolist())
        ax.legend(fontsize=8.2, loc="best")

    ax_vote = axes[1, 2]
    ks = sorted(set(vote_std["vote_counts"].keys()) | set(vote_inc["vote_counts"].keys()))
    v1 = [vote_std["vote_counts"].get(k, 0) for k in ks]
    v2 = [vote_inc["vote_counts"].get(k, 0) for k in ks]
    x = np.arange(len(ks))
    w = 0.36
    b1 = ax_vote.bar(x - w / 2, v1, width=w, color="#2CA02C", label="Mista padrão")
    b2 = ax_vote.bar(x + w / 2, v2, width=w, color="#9467BD", label="Mista incremental")
    ax_vote.bar_label(b1, padding=2, fontsize=9)
    ax_vote.bar_label(b2, padding=2, fontsize=9)
    ax_vote.set_xticks(x)
    ax_vote.set_xticklabels([f"k={k}" for k in ks])
    ax_vote.set_ylim(0, 5.8)
    ax_vote.set_ylabel("Número de votos (de 5 métricas)")
    ax_vote.set_title(
        f"6. Votação pela Maioria\nPadrão: k={vote_std['majority_k']} | Incremental: k={vote_inc['majority_k']}",
        fontsize=10.3,
        fontweight="bold",
    )
    ax_vote.legend(fontsize=8.2, loc="upper right")

    fig.suptitle(
        "Etapa 4 — K-Prototypes (Dados Mistos Nativos): Escolha de k pelas 5 Métricas",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_gamma_study(
    gamma_df: pd.DataFrame,
    init_df: pd.DataFrame,
    selected_gamma: float,
    out_path: Path,
) -> None:
    """Plota o efeito de gamma no equilíbrio numérico vs categórico + Cao vs Huang."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))

    # Painel 1: Trade-off Numérico (R²) vs Categórico (V de Cramér médio)
    ax0 = axes[0]
    ax0.plot(
        gamma_df["gamma"],
        gamma_df["numeric_r2"],
        marker="o",
        linewidth=2.3,
        color="#1F77B4",
        label="Separação Numérica (R² variância explicada)",
    )
    ax0.plot(
        gamma_df["gamma"],
        gamma_df["categorical_cramers_v_mean"],
        marker="s",
        linewidth=2.3,
        color="#E45756",
        label="Separação Categórica (V de Cramér médio)",
    )
    ax0.axvline(selected_gamma, color="#222222", linestyle="--", linewidth=1.2, label=f"Gamma escolhido ({selected_gamma})")
    ax0.set_xlabel("Parâmetro gamma (peso das variáveis categóricas)")
    ax0.set_ylabel("Índice de separação (0 a 1)")
    ax0.set_title("Trade-off de gamma (Slides 35–36)\nPequeno = favorece numéricas | Grande = categóricas", fontsize=10.2, fontweight="bold")
    ax0.legend(fontsize=8.0, loc="best")

    # Painel 2: Silhouette Gower e Razão Inter/Intra Gower por gamma
    ax1 = axes[1]
    l1 = ax1.plot(
        gamma_df["gamma"],
        gamma_df["silhouette_gower"],
        marker="o",
        linewidth=2.3,
        color="#2CA02C",
        label="Silhouette (Gower)",
    )
    ax1.axvline(selected_gamma, color="#222222", linestyle="--", linewidth=1.2)
    ax1.set_xlabel("Parâmetro gamma")
    ax1.set_ylabel("Silhouette Misto (Gower)", color="#2CA02C")
    ax1.tick_params(axis="y", labelcolor="#2CA02C")

    ax1_twin = ax1.twinx()
    l2 = ax1_twin.plot(
        gamma_df["gamma"],
        gamma_df["ratio_gower"],
        marker="^",
        linestyle="--",
        linewidth=2.0,
        color="#FF7F0E",
        label="Razão Inter/Intra (Gower)",
    )
    ax1_twin.set_ylabel("Razão Inter / Intra (Gower)", color="#FF7F0E")
    ax1_twin.tick_params(axis="y", labelcolor="#FF7F0E")
    ax1_twin.grid(False)

    lines = l1 + l2
    labels_l = [l.get_label() for l in lines]
    ax1.legend(lines, labels_l, fontsize=8.2, loc="best")
    ax1.set_title(
        f"Qualidade Global Mista por gamma (k = {int(gamma_df['k'].iloc[0])})\nAvaliação via Distância de Gower",
        fontsize=10.2,
        fontweight="bold",
    )

    # Painel 3: Cao vs Huang (ARI estabilidade)
    ax2 = axes[2]
    cfg_labels = [f"{r['init']}\n(gamma={r['gamma']})" for _, r in init_df.iterrows()]
    colors = ["#2CA02C" if r["init"] == "Cao" else "#1F77B4" for _, r in init_df.iterrows()]
    bars = ax2.bar(cfg_labels, init_df["ari_stability_mean"], color=colors, alpha=0.9)
    ax2.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Estabilidade ARI médio (5 sementes)")
    ax2.set_title("Inicialização Cao vs. Huang\n(Estabilidade entre Sementes)", fontsize=10.2, fontweight="bold")

    fig.suptitle(
        f"Etapa 4 — K-Prototypes: Estudo Paramétrico de gamma e Inicialização (k = {int(gamma_df['k'].iloc[0])})",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_kp_pca_and_categories(
    X_enc_arr: np.ndarray,
    df_clean: pd.DataFrame,
    labels: np.ndarray,
    k: int,
    gamma: float,
    out_path: Path,
) -> None:
    """Projeção PCA 2D + composição de tipo_contrato e fibra_optica por cluster."""
    sns.set_theme(style="whitegrid", context="notebook")
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_enc_arr)
    var_exp = pca.explained_variance_ratio_ * 100.0
    palette = sns.color_palette("tab10", k)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))

    # Painel 1: PCA 2D
    ax0 = axes[0]
    for c_id in range(k):
        mask = labels == c_id
        ax0.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            s=13,
            alpha=0.45,
            color=palette[c_id],
            label=f"Cluster {c_id + 1} (n={int(mask.sum())})",
        )
    ax0.set_xlabel(f"PC1 ({var_exp[0]:.1f}% var.)")
    ax0.set_ylabel(f"PC2 ({var_exp[1]:.1f}% var.)")
    ax0.set_title(f"Projeção PCA 2D (Base Mista)\nK-Prototypes k={k}, gamma={gamma}", fontsize=10.3, fontweight="bold")
    ax0.legend(fontsize=8.2, loc="best")

    # Painel 2: Composição de tipo_contrato por cluster
    tmp = df_clean.copy()
    tmp["Cluster"] = [f"C{c + 1}" for c in labels]
    ct_contrato = pd.crosstab(tmp["Cluster"], tmp["tipo_contrato"], normalize="index") * 100.0
    ct_contrato.plot(kind="bar", stacked=True, ax=axes[1], colormap="Set2", edgecolor="white")
    axes[1].set_title("Distribuição de Tipo de Contrato (%)", fontsize=10.3, fontweight="bold")
    axes[1].set_xlabel("Cluster")
    axes[1].set_ylabel("Percentual (%)")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Contrato", fontsize=8.2, title_fontsize=8.5, loc="upper right")

    # Painel 3: Composição de fibra_optica e debito_automatico (% Sim) por cluster
    bin_summary = tmp.groupby("Cluster")[["fibra_optica", "debito_automatico"]].mean() * 100.0
    bin_summary.columns = ["Fibra Óptica (% Sim)", "Débito Automático (% Sim)"]
    bin_summary.plot(kind="bar", ax=axes[2], color=["#4C78A8", "#F58518"], edgecolor="white")
    axes[2].set_title("Presença de Fibra Óptica e Débito Automático", fontsize=10.3, fontweight="bold")
    axes[2].set_xlabel("Cluster")
    axes[2].set_ylabel("Percentual de 'Sim' (%)")
    axes[2].set_ylim(0, 112)
    axes[2].tick_params(axis="x", rotation=0)
    axes[2].legend(fontsize=8.2, loc="upper right")

    fig.suptitle(
        f"Etapa 4 — K-Prototypes Selecionado (k = {k}, gamma = {gamma}, n = {len(labels)})",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_stage4_kprototypes(
    input_csv: Path | str = DEFAULT_INPUT_CSV,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    k_range: list[int] = K_RANGE_DEFAULT,
    gamma_grid: list[float] = GAMMA_GRID_DEFAULT,
) -> dict[str, Any]:
    """Executa integralmente a Etapa 4 (K-Prototypes) e salva tabelas, rótulos e gráficos."""
    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_clean, _ = load_principal_cohort_unsupervised(input_csv)
    bundle = build_unsupervised_views(df_clean, scaler_type="standard")

    kproto_df = bundle.views["kprototypes_native"]
    kproto_inc_df = bundle.views["kprototypes_incremental_native"]
    cat_indices = bundle.views["kprototypes_categorical_indices"]
    X_enc = bundle.views["mixed_encoded_zscore"]
    X_enc_inc = bundle.views["mixed_encoded_inc_zscore"]
    df_cat_raw = kproto_df.iloc[:, cat_indices].copy()

    # Matriz de Gower pré-computada uma única vez (reutilizada em todas as avaliações)
    D_gower = compute_gower_distance_matrix(
        X_num=df_clean[NUMERIC_COLS],
        X_cat=df_clean[CATEGORICAL_COLS + BINARY_COLS],
    )
    D_gower_inc = compute_gower_distance_matrix(
        X_num=bundle.incremental_df.iloc[:, :6],
        X_cat=df_clean[CATEGORICAL_COLS + BINARY_COLS],
    )

    # 1. Varredura k = 2..10 com gamma heurístico padrão (auto da kmodes = 0.5)
    df_kp_std, vote_std, labels_std_by_k, gammas_std = sweep_kprototypes_k(
        kproto_df=kproto_df,
        cat_indices=cat_indices,
        X_eval_encoded=X_enc,
        D_gower=D_gower,
        df_cat_raw=df_cat_raw,
        k_range=k_range,
        gamma=None,  # padrão kmodes (= 0.5 * DP médio = 0.5)
        init="Cao",
        n_init=3,
        max_iter=40,
        random_state=42,
        view_name="kprototypes_native",
    )

    df_kp_inc, vote_inc, labels_inc_by_k, _ = sweep_kprototypes_k(
        kproto_df=kproto_inc_df,
        cat_indices=cat_indices,
        X_eval_encoded=X_enc_inc,
        D_gower=D_gower_inc,
        df_cat_raw=df_cat_raw,
        k_range=k_range,
        gamma=None,
        init="Cao",
        n_init=3,
        max_iter=40,
        random_state=42,
        view_name="kprototypes_incremental_native",
    )

    df_kp_std.to_csv(tables_dir / "etapa4_kprototypes_metricas_padrao.csv", index=False)
    df_kp_inc.to_csv(tables_dir / "etapa4_kprototypes_metricas_incremental.csv", index=False)

    best_k = int(vote_std["majority_k"])

    # 2. Estudo paramétrico de gamma e inicialização (Cao vs Huang) no k eleito
    gamma_df, init_df, labels_by_gamma = evaluate_kprototypes_gamma_and_init(
        kproto_df=kproto_df,
        cat_indices=cat_indices,
        X_eval_encoded=X_enc,
        D_gower=D_gower,
        df_cat_raw=df_cat_raw,
        k=best_k,
        gamma_grid=gamma_grid,
        random_state=42,
    )
    gamma_df.to_csv(tables_dir / "etapa4_kprototypes_variacao_gamma.csv", index=False)
    init_df.to_csv(tables_dir / "etapa4_kprototypes_inicializacao_cao_huang.csv", index=False)

    # Seleciona o melhor gamma equilibrando Silhouette Gower (evitando colapso em 100% categórico
    # ou 100% numérico): selecionamos o melhor gamma dentro da faixa equilibrada [0.5, 1.5]
    # que inclui o padrão kmodes (0.5) e a heurística da aula (1.0).
    balanced_gammas = gamma_df[(gamma_df["gamma"] >= 0.5) & (gamma_df["gamma"] <= 1.5)]
    best_gamma_row = balanced_gammas.loc[balanced_gammas["silhouette_gower"].idxmax()]
    selected_gamma = float(best_gamma_row["gamma"])

    # Modelo final K-Prototypes no k eleito + gamma selecionado (com n_init=10 para robustez)
    kp_final = KPrototypes(
        n_clusters=best_k,
        init="Cao",
        n_init=5,
        max_iter=60,
        gamma=selected_gamma,
        random_state=42,
        n_jobs=1,
        verbose=0,
    )
    X_mixed_arr = kproto_df.to_numpy(dtype=object)
    labels_final = kp_final.fit_predict(X_mixed_arr, categorical=cat_indices)

    # Também guarda a versão com k=3 (caso best_k != 3) e a versão gamma=1.0 (heurística aula)
    labels_gamma1 = labels_by_gamma.get(1.0, labels_final)
    labels_k3 = labels_std_by_k.get(3, labels_final)

    # Distâncias Intra/Inter finais (Gower + K-Prototypes)
    dist_gower_final = compute_intra_inter_distances(labels_final, distance_matrix=D_gower, exclude_noise=False)
    D_kp_final = compute_kprototypes_distance_matrix(
        kproto_df.iloc[:, : cat_indices[0]].to_numpy(dtype=float),
        df_cat_raw,
        gamma=selected_gamma,
        sqrt_metric=True,
    )
    dist_kp_final = compute_intra_inter_distances(labels_final, distance_matrix=D_kp_final, exclude_noise=False)
    ev_final = evaluate_clustering_partition(
        labels=labels_final,
        X=X_enc.to_numpy(dtype=float),
        inertia_or_cost=float(kp_final.cost_),
        distance_matrix=D_gower,
        exclude_noise=False,
    )

    pd.DataFrame(dist_gower_final["per_cluster_summary"]).to_csv(
        tables_dir / "etapa4_kprototypes_resumo_por_cluster.csv", index=False
    )

    # Exporta rótulos
    labels_out = pd.DataFrame(
        {
            "kprototypes_cluster": labels_final,
            "kprototypes_gamma_default_cluster": labels_std_by_k[best_k],
            "kprototypes_gamma1_cluster": labels_gamma1,
            "kprototypes_incremental_cluster": labels_inc_by_k[int(vote_inc["majority_k"])],
            "kprototypes_k3_cluster": labels_k3,
        }
    )
    labels_out.to_csv(processed_dir / "labels_kprototypes.csv", index=False)

    # Gera figuras
    _plot_kp_5metrics(df_kp_std, vote_std, df_kp_inc, vote_inc, figures_dir / "etapa4_kprototypes_5metricas.png")
    _plot_gamma_study(gamma_df, init_df, selected_gamma, figures_dir / "etapa4_kprototypes_variacao_gamma.png")
    _plot_kp_pca_and_categories(
        X_enc.to_numpy(dtype=float),
        df_clean,
        labels_final,
        k=best_k,
        gamma=selected_gamma,
        out_path=figures_dir / "etapa4_kprototypes_pca_clusters.png",
    )

    # Resumo JSON
    r2_final = numeric_variance_explained(kproto_df.iloc[:, : cat_indices[0]].to_numpy(dtype=float), labels_final)
    cv_final, cv_by_col_final = mean_categorical_cramers_v(df_cat_raw, labels_final)

    summary = {
        "k_range": k_range,
        "gamma_default_kmodes": round(float(gammas_std[best_k]), 4),
        "gamma_heuristic_lecture_mean_std": 1.0,
        "voting_standard": vote_std,
        "voting_incremental": vote_inc,
        "selected_model": {
            "k": best_k,
            "gamma": selected_gamma,
            "init": "Cao",
            "n_init": 5,
            "cost": round(float(kp_final.cost_), 2),
            "silhouette_gower": round(float(ev_final["silhouette"]), 4),
            "silhouette_kp_metric": round(float(silhouette_score(D_kp_final, labels_final, metric="precomputed")), 4),
            "calinski_harabasz_mixed": round(float(ev_final["calinski_harabasz"]), 2),
            "davies_bouldin_mixed": round(float(ev_final["davies_bouldin"]), 4),
            "bic_mixed": round(float(ev_final["bic"]), 2),
            "intra_gower": round(float(dist_gower_final["intra_pairwise_mean"]), 4),
            "inter_gower": round(float(dist_gower_final["inter_pairwise_mean"]), 4),
            "ratio_gower": round(float(dist_gower_final["ratio_pairwise_inter_intra"]), 4),
            "intra_kp_dist": round(float(dist_kp_final["intra_pairwise_mean"]), 4),
            "inter_kp_dist": round(float(dist_kp_final["inter_pairwise_mean"]), 4),
            "ratio_kp_dist": round(float(dist_kp_final["ratio_pairwise_inter_intra"]), 4),
            "numeric_r2": round(r2_final, 4),
            "categorical_cramers_v_mean": round(cv_final, 4),
            "categorical_cramers_v_by_col": cv_by_col_final,
            "per_cluster_gower": dist_gower_final["per_cluster_summary"],
        },
        "gamma_study": gamma_df.to_dict(orient="records"),
        "init_study": init_df.to_dict(orient="records"),
    }

    with open(processed_dir / "stage4_kprototypes_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    res = run_stage4_kprototypes()
    print("=== ETAPA 4 (K-PROTOTYPES) CONCLUÍDA ===")
    print("Votação padrão:", res["voting_standard"]["votes_by_metric"], "->", res["voting_standard"]["tie_resolution_note"])
    print("Votação incremental:", res["voting_incremental"]["votes_by_metric"], "->", res["voting_incremental"]["tie_resolution_note"])
    print("\nModelo Selecionado:")
    print(json.dumps(res["selected_model"], indent=2, ensure_ascii=False))
