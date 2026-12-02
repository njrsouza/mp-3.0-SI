"""Etapa 5: Experimentos sistemáticos com DBSCAN (Integrante 4).

Alinhamento teórico (Aula de Clustering — Slides 38–51 e 54):
1. Estimação de `minPts` (`min_samples`) pelas heurísticas da aula:
   - `minPts >= D + 1` e `minPts = 2 * D`, mais valores maiores para bases de ~5.000
     registros com ruído.
2. Estimação de `eps` (ε) pelo **gráfico de distância k (k-distance plot)** (Slides 48–49):
   - Para cada cliente, calcula a distância até o k-ésimo vizinho mais próximo,
     ordena em ordem crescente e identifica o "cotovelo" (transição denso -> esparso).
3. Grade sistemática `(eps, min_samples)` em três cenários complementares:
   - Cenário A: 6 variáveis numéricas padronizadas (distância Euclidiana).
   - Cenário B: 10 variáveis mistas com **distância de Gower** pré-computada (em [0, 1]),
     permitindo que o DBSCAN incorpore contrato, pagamento, fibra óptica e débito.
   - Cenário C: Espaço numérico incremental (6D) e projeção PCA 2D (para ilustrar o
     efeito da maldição da dimensionalidade na densidade).
4. Avaliação crítica: número de clusters encontrados, percentual de ruído (-1),
   concentração do maior cluster (evitando soluções degeneradas), Silhouette,
   Calinski-Harabasz, Davies-Bouldin e distâncias Intra/Inter-cluster.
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
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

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
    evaluate_clustering_partition,
)


def compute_k_distances(
    X: np.ndarray | None = None,
    distance_matrix: np.ndarray | None = None,
    k: int = 12,
) -> tuple[np.ndarray, float]:
    """Calcula distâncias ordenadas até o k-ésimo vizinho mais próximo e estima eps no cotovelo.

    Nota: Na curva k-distance crescente (côncava para cima), o cotovelo é o ponto mais
    distante abaixo da reta que liga o ponto inicial (0, d_min) ao ponto final (n-1, d_max).
    """
    if distance_matrix is not None:
        nn = NearestNeighbors(n_neighbors=k, metric="precomputed")
        nn.fit(distance_matrix)
        dists, _ = nn.kneighbors(distance_matrix)
    elif X is not None:
        nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        nn.fit(X)
        dists, _ = nn.kneighbors(X)
    else:
        raise ValueError("Forneça X ou distance_matrix.")

    k_dists = np.sort(dists[:, -1])
    n = len(k_dists)
    x_norm = np.linspace(0.0, 1.0, n)
    y_span = float(k_dists[-1] - k_dists[0])
    if y_span <= 0:
        return k_dists, float(k_dists[0])

    y_norm = (k_dists - k_dists[0]) / y_span
    # Reta diagonal de (0, 0) a (1, 1): para curva crescente côncava para cima,
    # a distância perpendicular abaixo da reta é proporcional a (x_norm - y_norm) / sqrt(2)
    elbow_score = x_norm - y_norm
    elbow_idx = int(np.argmax(elbow_score))
    eps_elbow = float(k_dists[elbow_idx])
    return k_dists, eps_elbow


def run_dbscan_grid(
    eps_values: list[float],
    min_samples_values: list[int],
    X_eval: np.ndarray,
    X_fit: np.ndarray | None = None,
    distance_matrix_fit: np.ndarray | None = None,
    distance_matrix_eval: np.ndarray | None = None,
    scenario_name: str = "numeric_euclidean",
) -> tuple[pd.DataFrame, dict[tuple[float, int], np.ndarray]]:
    """Executa grade sistemática `(eps, min_samples)` e registra métricas completas."""
    rows: list[dict[str, Any]] = []
    labels_store: dict[tuple[float, int], np.ndarray] = {}
    n_total = len(X_eval)

    for ms in min_samples_values:
        for eps in eps_values:
            if distance_matrix_fit is not None:
                db = DBSCAN(eps=float(eps), min_samples=int(ms), metric="precomputed")
                labels = db.fit_predict(distance_matrix_fit)
            else:
                db = DBSCAN(eps=float(eps), min_samples=int(ms), metric="euclidean")
                labels = db.fit_predict(X_fit)

            labels_store[(round(float(eps), 4), int(ms))] = labels

            valid_mask = labels != -1
            valid_labels = labels[valid_mask]
            unique_valid = np.unique(valid_labels)
            n_clusters = int(len(unique_valid))
            noise_count = int(np.sum(~valid_mask))
            noise_pct = round(100.0 * noise_count / n_total, 2)

            if n_clusters > 0:
                counts = [int(np.sum(valid_labels == c)) for c in unique_valid]
                largest_pct_total = round(100.0 * max(counts) / n_total, 2)
                largest_pct_valid = round(100.0 * max(counts) / len(valid_labels), 2)
                smallest_size = int(min(counts))
            else:
                largest_pct_total = 0.0
                largest_pct_valid = 0.0
                smallest_size = 0

            # Só calcula métricas pesadas (Silhouette/Intra-Inter) se houver 2 <= n_clusters <= 30
            if 2 <= n_clusters <= 30:
                ev = evaluate_clustering_partition(
                    labels=labels,
                    X=X_eval,
                    distance_matrix=distance_matrix_eval,
                    exclude_noise=True,
                )
                sil = ev["silhouette"]
                ch = ev["calinski_harabasz"]
                db_idx = ev["davies_bouldin"]
                bic = ev["bic"]
                intra_pw = ev["intra_pairwise_mean"]
                inter_pw = ev["inter_pairwise_mean"]
                ratio_pw = ev["ratio_pairwise_inter_intra"]
            else:
                sil = float("nan")
                ch = float("nan")
                db_idx = float("nan")
                bic = float("nan")
                intra_pw = float("nan")
                inter_pw = float("nan")
                ratio_pw = float("nan")

            rows.append(
                {
                    "scenario": scenario_name,
                    "eps": round(float(eps), 4),
                    "min_samples": int(ms),
                    "n_clusters": n_clusters,
                    "noise_count": noise_count,
                    "noise_pct": noise_pct,
                    "largest_cluster_pct_total": largest_pct_total,
                    "largest_cluster_pct_valid": largest_pct_valid,
                    "smallest_cluster_size": smallest_size,
                    "silhouette": round(float(sil), 4) if np.isfinite(sil) else float("nan"),
                    "calinski_harabasz": round(float(ch), 2) if np.isfinite(ch) else float("nan"),
                    "davies_bouldin": round(float(db_idx), 4) if np.isfinite(db_idx) else float("nan"),
                    "bic": round(float(bic), 2) if np.isfinite(bic) else float("nan"),
                    "intra_pairwise_mean": round(float(intra_pw), 4) if np.isfinite(intra_pw) else float("nan"),
                    "inter_pairwise_mean": round(float(inter_pw), 4) if np.isfinite(inter_pw) else float("nan"),
                    "ratio_pairwise_inter_intra": round(float(ratio_pw), 4) if np.isfinite(ratio_pw) else float("nan"),
                }
            )

    return pd.DataFrame(rows), labels_store


def select_best_dbscan_row(
    grid_df: pd.DataFrame,
    max_noise_pct: float = 40.0,
    max_largest_valid_pct: float = 88.0,
    max_clusters: int = 12,
) -> tuple[pd.Series | None, str]:
    """Seleciona a melhor configuração não-degenerada do DBSCAN de forma transparente."""
    candidates = grid_df[
        (grid_df["n_clusters"] >= 2)
        & (grid_df["n_clusters"] <= max_clusters)
        & (grid_df["noise_pct"] <= max_noise_pct)
        & (grid_df["largest_cluster_pct_valid"] <= max_largest_valid_pct)
        & (grid_df["silhouette"].notna())
    ].copy()

    if len(candidates) > 0:
        best = candidates.loc[candidates["silhouette"].idxmax()]
        note = (
            f"Configuração não-degenerada selecionada (2..{max_clusters} clusters, ruído <= {max_noise_pct}%, "
            f"maior cluster <= {max_largest_valid_pct}% dos válidos): eps={best['eps']}, "
            f"min_samples={int(best['min_samples'])} -> {int(best['n_clusters'])} clusters, "
            f"ruído={best['noise_pct']:.1f}%, Silhouette={best['silhouette']:.4f}."
        )
        return best, note

    # Fallback relaxado caso o espaço contínuo não tenha clusters densos bem separados
    fallback = grid_df[
        (grid_df["n_clusters"] >= 2) & (grid_df["silhouette"].notna())
    ].copy()
    if len(fallback) > 0:
        # Prioriza menor ruído razoável + maior Silhouette
        fallback_reasonable = fallback[fallback["noise_pct"] <= 60.0]
        pool = fallback_reasonable if len(fallback_reasonable) > 0 else fallback
        best = pool.loc[pool["silhouette"].idxmax()]
        note = (
            f"Fallback (espaço contínuo sem múltiplos clusters balanceados sob filtros estritos): "
            f"eps={best['eps']}, min_samples={int(best['min_samples'])} -> {int(best['n_clusters'])} clusters, "
            f"ruído={best['noise_pct']:.1f}%, maior cluster={best['largest_cluster_pct_valid']:.1f}% dos válidos, "
            f"Silhouette={best['silhouette']:.4f}."
        )
        return best, note

    return None, "Nenhuma configuração produziu >= 2 clusters válidos."


def _plot_kdistance_curves(
    kdist_num: dict[int, tuple[np.ndarray, float]],
    kdist_gower: dict[int, tuple[np.ndarray, float]],
    out_path: Path,
) -> None:
    """Plota os gráficos de distância k (Slides 48–49) para Euclidiana 6D e Mista Gower."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    ax0 = axes[0]
    palette0 = sns.color_palette("viridis", len(kdist_num))
    for color, (k, (dists, eps_e)) in zip(palette0, kdist_num.items()):
        ax0.plot(dists, linewidth=2.0, color=color, label=f"minPts={k} (cotovelo eps≈{eps_e:.2f})")
        ax0.axhline(eps_e, color=color, linestyle=":", linewidth=1.1, alpha=0.7)
    ax0.set_title(
        "Gráfico k-distance — Espaço Numérico 6D (Euclidiana)\nHeurísticas: D+1=7, 2·D=12 e valores maiores",
        fontsize=10.5,
        fontweight="bold",
    )
    ax0.set_xlabel("Clientes ordenados pela distância ao k-ésimo vizinho")
    ax0.set_ylabel("Distância Euclidiana ao k-ésimo vizinho")
    ax0.legend(fontsize=8.5, loc="upper left")

    ax1 = axes[1]
    palette1 = sns.color_palette("magma", len(kdist_gower))
    for color, (k, (dists, eps_e)) in zip(palette1, kdist_gower.items()):
        ax1.plot(dists, linewidth=2.0, color=color, label=f"minPts={k} (cotovelo eps≈{eps_e:.3f})")
        ax1.axhline(eps_e, color=color, linestyle=":", linewidth=1.1, alpha=0.7)
    ax1.set_title(
        "Gráfico k-distance — Dados Mistos 10D (Distância de Gower)\nHeurísticas: D+1=11, 2·D=20 e valores maiores",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_xlabel("Clientes ordenados pela distância ao k-ésimo vizinho")
    ax1.set_ylabel("Distância de Gower ao k-ésimo vizinho [0, 1]")
    ax1.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(
        "Etapa 5 — DBSCAN: Estimação de eps (ε) pelo Gráfico de Distância k (Slides 48–49)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_dbscan_heatmaps(
    grid_df: pd.DataFrame,
    scenario_title: str,
    out_path: Path,
) -> None:
    """Plota 3 heatmaps da grade `(eps, min_samples)`: nº clusters, % ruído e Silhouette."""
    sns.set_theme(style="white", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    piv_n = grid_df.pivot(index="min_samples", columns="eps", values="n_clusters")
    piv_noise = grid_df.pivot(index="min_samples", columns="eps", values="noise_pct")
    piv_sil = grid_df.pivot(index="min_samples", columns="eps", values="silhouette")

    sns.heatmap(piv_n, annot=True, fmt=".0f", cmap="YlGnBu", ax=axes[0], cbar_kws={"shrink": 0.8})
    axes[0].set_title("Número de Clusters Encontrados", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("eps (ε)")
    axes[0].set_ylabel("min_samples (minPts)")
    axes[0].tick_params(axis="x", rotation=45)

    sns.heatmap(piv_noise, annot=True, fmt=".1f", cmap="OrRd", ax=axes[1], cbar_kws={"shrink": 0.8})
    axes[1].set_title("Percentual de Ruído (-1) [%]", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("eps (ε)")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=45)

    sns.heatmap(
        piv_sil,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        vmin=-0.2,
        vmax=0.6,
        ax=axes[2],
        cbar_kws={"shrink": 0.8},
    )
    axes[2].set_title("Silhouette Score (clusters válidos)\n(vazio = < 2 ou > 30 clusters)", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("eps (ε)")
    axes[2].set_ylabel("")
    axes[2].tick_params(axis="x", rotation=45)

    fig.suptitle(
        f"Etapa 5 — DBSCAN: Sensibilidade da Grade (eps × min_samples) — {scenario_title}",
        fontsize=12.8,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_dbscan_clusters_and_noise(
    X_2d_gower: np.ndarray,
    labels_gower: np.ndarray,
    gower_title: str,
    X_2d_num: np.ndarray,
    labels_num: np.ndarray,
    num_title: str,
    out_path: Path,
) -> None:
    """Visualiza os clusters e pontos de ruído (-1) encontrados pelo DBSCAN."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))

    for ax, X2d, lbls, title in [
        (axes[0], X_2d_gower, labels_gower, gower_title),
        (axes[1], X_2d_num, labels_num, num_title),
    ]:
        noise_mask = lbls == -1
        valid_lbls = sorted(c for c in np.unique(lbls) if c != -1)
        palette = sns.color_palette("tab10", max(len(valid_lbls), 1))

        if noise_mask.any():
            ax.scatter(
                X2d[noise_mask, 0],
                X2d[noise_mask, 1],
                s=14,
                alpha=0.55,
                c="#7F7F7F",
                marker="x",
                label=f"Ruído / Outliers (-1) (n={int(noise_mask.sum())})",
            )

        for idx, c in enumerate(valid_lbls):
            mask = lbls == c
            lbl_txt = f"Cluster {c + 1} (n={int(mask.sum())})" if idx < 8 else None
            ax.scatter(
                X2d[mask, 0],
                X2d[mask, 1],
                s=14,
                alpha=0.55,
                color=palette[idx % len(palette)],
                label=lbl_txt,
            )

        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.0, loc="best", ncol=1 if len(valid_lbls) <= 5 else 2)

    fig.suptitle(
        "Etapa 5 — DBSCAN: Clusters Densos vs. Pontos de Ruído / Outliers (-1)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_stage5_dbscan(
    input_csv: Path | str = DEFAULT_INPUT_CSV,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """Executa integralmente a Etapa 5 (DBSCAN) e exporta tabelas, rótulos e gráficos."""
    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_clean, _ = load_principal_cohort_unsupervised(input_csv)
    bundle = build_unsupervised_views(df_clean, scaler_type="standard")

    X_num = bundle.views["numeric_scaled"].to_numpy(dtype=float)
    X_enc = bundle.views["mixed_encoded_zscore"].to_numpy(dtype=float)
    assert_strictly_unsupervised(bundle.views["numeric_scaled"], context="dbscan_numeric")

    # Distância mista de Gower (10 variáveis)
    D_gower = compute_gower_distance_matrix(
        X_num=df_clean[NUMERIC_COLS],
        X_cat=df_clean[CATEGORICAL_COLS + BINARY_COLS],
    )

    # 1. Gráficos k-distance para heurísticas da aula (D+1, 2*D e maiores)
    minpts_num_list = [7, 12, 20, 30, 50]
    minpts_gower_list = [11, 20, 30, 50, 80]

    kdist_num = {k: compute_k_distances(X=X_num, k=k) for k in minpts_num_list}
    kdist_gower = {k: compute_k_distances(distance_matrix=D_gower, k=k) for k in minpts_gower_list}

    _plot_kdistance_curves(kdist_num, kdist_gower, figures_dir / "etapa5_dbscan_kdistance.png")

    # 2. Grade sistemática Cenário A: Numérico 6D (Euclidiano)
    eps_num_grid = [0.6, 0.75, 0.9, 1.05, 1.2, 1.35, 1.5, 1.7, 1.9, 2.2]
    grid_num_df, labels_num_store = run_dbscan_grid(
        eps_values=eps_num_grid,
        min_samples_values=minpts_num_list,
        X_eval=X_num,
        X_fit=X_num,
        distance_matrix_fit=None,
        distance_matrix_eval=None,
        scenario_name="numeric_euclidean_6d",
    )
    grid_num_df.to_csv(tables_dir / "etapa5_dbscan_grade_numerica.csv", index=False)

    # 3. Grade sistemática Cenário B: Misto 10D (Distância de Gower pré-computada)
    eps_gower_grid = [0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25]
    grid_gower_df, labels_gower_store = run_dbscan_grid(
        eps_values=eps_gower_grid,
        min_samples_values=minpts_gower_list,
        X_eval=X_enc,
        X_fit=None,
        distance_matrix_fit=D_gower,
        distance_matrix_eval=D_gower,
        scenario_name="mixed_gower_10d",
    )
    grid_gower_df.to_csv(tables_dir / "etapa5_dbscan_grade_mista_gower.csv", index=False)

    # 4. Cenário C (diagnóstico de dimensionalidade): PCA 2D das 6 numéricas
    pca_num = PCA(n_components=2, random_state=42)
    X_pca2 = pca_num.fit_transform(X_num)
    eps_pca_grid = [0.15, 0.22, 0.30, 0.38, 0.48, 0.60, 0.75]
    grid_pca_df, labels_pca_store = run_dbscan_grid(
        eps_values=eps_pca_grid,
        min_samples_values=[5, 10, 20, 35, 50],
        X_eval=X_pca2,
        X_fit=X_pca2,
        scenario_name="numeric_pca_2d",
    )
    grid_pca_df.to_csv(tables_dir / "etapa5_dbscan_grade_pca2d.csv", index=False)

    # 5. Seleção dos melhores modelos por cenário
    best_gower_row, gower_note = select_best_dbscan_row(
        grid_gower_df, max_noise_pct=35.0, max_largest_valid_pct=70.0, max_clusters=12
    )
    best_num_row, num_note = select_best_dbscan_row(
        grid_num_df, max_noise_pct=40.0, max_largest_valid_pct=88.0, max_clusters=12
    )
    best_pca_row, pca_note = select_best_dbscan_row(
        grid_pca_df, max_noise_pct=35.0, max_largest_valid_pct=88.0, max_clusters=12
    )

    # Extrai rótulos selecionados (e fallback de detecção de outliers no 6D caso 6D tenha 1 cluster dominante)
    if best_gower_row is not None:
        key_g = (round(float(best_gower_row["eps"]), 4), int(best_gower_row["min_samples"]))
        labels_gower_best = labels_gower_store[key_g]
    else:
        # Pega melhor configuração com mais de 1 cluster ou menor ruído razoável
        fallback_g = grid_gower_df[grid_gower_df["n_clusters"] >= 2].sort_values("noise_pct").iloc[0]
        key_g = (round(float(fallback_g["eps"]), 4), int(fallback_g["min_samples"]))
        labels_gower_best = labels_gower_store[key_g]
        best_gower_row = fallback_g

    if best_num_row is not None:
        key_n = (round(float(best_num_row["eps"]), 4), int(best_num_row["min_samples"]))
        labels_num_best = labels_num_store[key_n]
    else:
        # No 6D contínuo, escolhe a configuração ao redor do cotovelo k=12 que destaca ~5-15% de outliers
        eps_k12 = kdist_num[12][1]
        closest_eps = min(eps_num_grid, key=lambda e: abs(e - eps_k12))
        key_n = (round(float(closest_eps), 4), 12)
        labels_num_best = labels_num_store[key_n]
        best_num_row = grid_num_df[
            (grid_num_df["eps"] == key_n[0]) & (grid_num_df["min_samples"] == key_n[1])
        ].iloc[0]
        num_note = (
            f"No espaço numérico contínuo 6D, o DBSCAN forma 1 grande nuvem contínua + outliers "
            f"(sem separação multi-cluster balanceada). No cotovelo k=12 (eps={key_n[0]}), identifica "
            f"{int(best_num_row['n_clusters'])} cluster(s) e {best_num_row['noise_pct']:.1f}% de outliers (-1)."
        )

    # Também avalia uma configuração de referência para "detector de outliers 6D" (~5-12% de ruído)
    outlier_candidates = grid_num_df[
        (grid_num_df["min_samples"] == 12)
        & (grid_num_df["noise_pct"] >= 3.0)
        & (grid_num_df["noise_pct"] <= 15.0)
    ]
    if len(outlier_candidates) > 0:
        out_row = outlier_candidates.iloc[0]
        labels_num_outliers = labels_num_store[(round(float(out_row["eps"]), 4), int(out_row["min_samples"]))]
    else:
        labels_num_outliers = labels_num_best

    # Distâncias Intra/Inter detalhadas
    dist_gower_detail = compute_intra_inter_distances(
        labels_gower_best, distance_matrix=D_gower, exclude_noise=True
    )
    dist_num_detail = compute_intra_inter_distances(
        labels_num_best, X=X_num, exclude_noise=True
    )
    pd.DataFrame(dist_gower_detail["per_cluster_summary"]).to_csv(
        tables_dir / "etapa5_dbscan_resumo_por_cluster_gower.csv", index=False
    )

    # Exporta rótulos
    labels_out = pd.DataFrame(
        {
            "dbscan_gower_cluster": labels_gower_best,
            "dbscan_numeric_cluster": labels_num_best,
            "dbscan_numeric_outliers_cluster": labels_num_outliers,
        }
    )
    labels_out.to_csv(processed_dir / "labels_dbscan.csv", index=False)

    # Gera heatmaps (Misto Gower e Numérico 6D) + scatter clusters vs ruído
    _plot_dbscan_heatmaps(
        grid_gower_df,
        scenario_title="Dados Mistos 10D (Distância de Gower)",
        out_path=figures_dir / "etapa5_dbscan_grid_heatmap_gower.png",
    )
    _plot_dbscan_heatmaps(
        grid_num_df,
        scenario_title="Espaço Numérico 6D (Euclidiana Z-score)",
        out_path=figures_dir / "etapa5_dbscan_grid_heatmap_numerico.png",
    )

    pca_mix = PCA(n_components=2, random_state=42)
    X_2d_mix = pca_mix.fit_transform(X_enc)
    _plot_dbscan_clusters_and_noise(
        X_2d_gower=X_2d_mix,
        labels_gower=labels_gower_best,
        gower_title=(
            f"DBSCAN Misto (Gower) — eps={best_gower_row['eps']}, minPts={int(best_gower_row['min_samples'])}\n"
            f"{int(best_gower_row['n_clusters'])} clusters | Ruído: {best_gower_row['noise_pct']:.1f}% | "
            f"Sil={best_gower_row['silhouette']:.3f}"
        ),
        X_2d_num=X_pca2,
        labels_num=labels_num_best,
        num_title=(
            f"DBSCAN Numérico 6D (Euclidiana) — eps={best_num_row['eps']}, minPts={int(best_num_row['min_samples'])}\n"
            f"{int(best_num_row['n_clusters'])} cluster(s) | Ruído: {best_num_row['noise_pct']:.1f}%"
        ),
        out_path=figures_dir / "etapa5_dbscan_clusters_ruido.png",
    )

    # Resumo JSON
    summary = {
        "k_distance_elbows_numeric": {str(k): round(v[1], 4) for k, v in kdist_num.items()},
        "k_distance_elbows_gower": {str(k): round(v[1], 4) for k, v in kdist_gower.items()},
        "selected_gower": {
            "note": gower_note,
            "metrics": {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in best_gower_row.to_dict().items()},
            "per_cluster": dist_gower_detail["per_cluster_summary"],
        },
        "selected_numeric_6d": {
            "note": num_note,
            "metrics": {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in best_num_row.to_dict().items()},
            "per_cluster": dist_num_detail["per_cluster_summary"],
        },
        "pca_2d_note": pca_note,
    }

    with open(processed_dir / "stage5_dbscan_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    res = run_stage5_dbscan()
    print("=== ETAPA 5 (DBSCAN) CONCLUÍDA ===")
    print("Cotovelos k-distance (Numérico 6D):", res["k_distance_elbows_numeric"])
    print("Cotovelos k-distance (Misto Gower):", res["k_distance_elbows_gower"])
    print("\nDBSCAN Misto (Gower):", res["selected_gower"]["note"])
    print("DBSCAN Numérico 6D:", res["selected_numeric_6d"]["note"])
    print("DBSCAN PCA 2D:", res["pca_2d_note"])
