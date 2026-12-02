"""Etapa 2: Módulo de métricas de avaliação não-supervisionada, votação do melhor k
e cálculo de distâncias Intra-cluster (Within) e Inter-cluster (Between).

Métricas implementadas (Especificação MP3 — Slide 7; Aula de Clustering — Slides 20–23):
1. Elbow (inércia / SSE / custo + detecção geométrica do joelho/cotovelo)
2. Silhouette (maior é melhor; suporta espaço Euclidiano ou matriz pré-computada mista)
3. Calinski-Harabasz (maior é melhor)
4. Davies-Bouldin (menor é melhor)
5. BIC — Bayesian Information Criterion (convenção de referência de Samuele Mazzanti /
   Pelleg & Moore 2000: BIC = log_likelihood - (p / 2) * ln(n), portanto MAIOR é melhor)
6. Distâncias Intra-cluster (compactação / Within) e Inter-cluster (separação / Between)
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


def _filter_noise(
    labels: np.ndarray,
    X: np.ndarray | None = None,
    distance_matrix: np.ndarray | None = None,
    exclude_noise: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, int, float]:
    """Separa pontos válidos dos pontos de ruído (-1, típicos do DBSCAN)."""
    labels_arr = np.asarray(labels)
    total = len(labels_arr)
    noise_mask = labels_arr == -1
    noise_count = int(np.sum(noise_mask))
    noise_pct = round(100.0 * noise_count / total, 2) if total > 0 else 0.0

    if exclude_noise and noise_count > 0:
        valid_mask = ~noise_mask
        labels_valid = labels_arr[valid_mask]
        X_valid = np.asarray(X, dtype=float)[valid_mask] if X is not None else None
        D_valid = (
            np.asarray(distance_matrix, dtype=float)[np.ix_(valid_mask, valid_mask)]
            if distance_matrix is not None
            else None
        )
        return labels_valid, X_valid, D_valid, noise_count, noise_pct

    X_arr = np.asarray(X, dtype=float) if X is not None else None
    D_arr = np.asarray(distance_matrix, dtype=float) if distance_matrix is not None else None
    return labels_arr, X_arr, D_arr, noise_count, noise_pct


def bic_score(
    X: np.ndarray | pd.DataFrame,
    labels: np.ndarray,
    exclude_noise: bool = True,
) -> float:
    """Calcula o BIC para partições de clustering seguindo a referência do Slide 7.

    Referência: Samuele Mazzanti (*Are You Still Using the Elbow Method?*) /
    Pelleg & Moore (2000, X-Means):
        BIC = log_likelihood - (n_parameters / 2) * ln(n_points)

    Nesta convenção, valores MAIORES de BIC indicam melhor equilíbrio entre
    qualidade de ajuste (verossimilhança) e parcimônia (penalidade pelo nº de clusters).
    """
    labels_valid, X_valid, _, _, _ = _filter_noise(labels, X=X, exclude_noise=exclude_noise)
    if X_valid is None or len(labels_valid) < 2:
        return float("nan")

    unique_labels = np.unique(labels_valid)
    n_clusters = len(unique_labels)
    if n_clusters < 1:
        return float("nan")

    n_points, n_dimensions = X_valid.shape
    if n_points <= n_clusters:
        return float("nan")

    # Número de parâmetros livres: pesos (k - 1) + centróides (k * d) + variância (1)
    n_parameters = (n_clusters - 1) + (n_dimensions * n_clusters) + 1

    log_likelihood = 0.0
    valid_clusters_used = 0
    for lbl in unique_labels:
        cluster_pts = X_valid[labels_valid == lbl]
        n_c = len(cluster_pts)
        if n_c <= 1:
            continue
        centroid = np.mean(cluster_pts, axis=0)
        variance = float(np.sum((cluster_pts - centroid) ** 2) / (n_c - 1))
        if variance <= 1e-12:
            continue

        log_likelihood += (
            n_c * math.log(n_c)
            - n_c * math.log(n_points)
            - (n_c * n_dimensions / 2.0) * math.log(2.0 * math.pi * variance)
            - (n_c - 1) / 2.0
        )
        valid_clusters_used += 1

    if valid_clusters_used == 0:
        return float("nan")

    return float(log_likelihood - (n_parameters / 2.0) * math.log(n_points))


def detect_elbow_k(
    k_values: list[int] | np.ndarray,
    costs: list[float] | np.ndarray,
) -> tuple[int, np.ndarray]:
    """Detecta geometricamente o 'cotovelo' (Elbow) na curva de custo/inércia.

    Método (Kneedle geométrico / distância máxima à corda):
    1. Normaliza os eixos k e custo para [0, 1] (para não depender de escala).
    2. Traça uma linha reta (corda) ligando o primeiro ponto (k_min) ao último (k_max).
    3. Calcula a distância perpendicular de cada ponto abaixo da corda até essa reta.
    4. O ponto mais afastado abaixo da reta corresponde à dobra mais acentuada (joelho).
    """
    ks = np.asarray(k_values, dtype=float)
    ys = np.asarray(costs, dtype=float)
    if len(ks) < 3:
        return int(ks[0]), np.zeros_like(ks)

    x_span = ks[-1] - ks[0]
    y_span = np.max(ys) - np.min(ys)
    if x_span == 0 or y_span == 0:
        return int(ks[0]), np.zeros_like(ks)

    x_norm = (ks - ks[0]) / x_span
    y_norm = (ys - np.min(ys)) / y_span

    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    # Distância com sinal (positiva para pontos ABAIXO da corda decrescente)
    signed_distances = np.zeros(len(ks), dtype=float)
    for i in range(len(ks)):
        pt = np.array([x_norm[i], y_norm[i]])
        # Produto vetorial 2D: (p2 - p1) x (p1 - pt)
        cross = line_vec[0] * (p1[1] - pt[1]) - line_vec[1] * (p1[0] - pt[0])
        signed_distances[i] = cross / line_len

    # Ignora os extremos (primeiro e último têm distância 0 por construção)
    interior = signed_distances.copy()
    interior[0] = -np.inf
    interior[-1] = -np.inf
    best_idx = int(np.argmax(interior))
    return int(ks[best_idx]), signed_distances


def compute_gower_distance_matrix(
    X_num: np.ndarray | pd.DataFrame | None = None,
    X_cat: np.ndarray | pd.DataFrame | None = None,
) -> np.ndarray:
    """Calcula a matriz de distância de Gower (em [0, 1]) para dados mistos.

    Para cada par de clientes (i, j):
    - Atributos numéricos: |x_i - x_j| / (max - min)
    - Atributos categóricos: 0 se iguais, 1 se diferentes (Simple Matching)
    - Distância final = média das dissimilaridades em todas as colunas.
    """
    n_samples = None
    total_cols = 0
    acc = None

    if X_num is not None:
        num_arr = np.asarray(X_num, dtype=np.float32)
        if num_arr.ndim == 1:
            num_arr = num_arr[:, None]
        n_samples = num_arr.shape[0]
        acc = np.zeros((n_samples, n_samples), dtype=np.float32)
        for j in range(num_arr.shape[1]):
            col = num_arr[:, j]
            col_range = float(np.max(col) - np.min(col))
            if col_range > 0:
                acc += np.abs(col[:, None] - col[None, :]) / col_range
            total_cols += 1

    if X_cat is not None:
        cat_df = pd.DataFrame(X_cat)
        if n_samples is None:
            n_samples = len(cat_df)
            acc = np.zeros((n_samples, n_samples), dtype=np.float32)
        for col_name in cat_df.columns:
            codes = pd.Categorical(cat_df[col_name]).codes
            acc += (codes[:, None] != codes[None, :]).astype(np.float32)
            total_cols += 1

    if acc is None or total_cols == 0:
        raise ValueError("Forneça ao menos X_num ou X_cat para calcular distância de Gower.")

    D = (acc / float(total_cols)).astype(np.float64)
    np.fill_diagonal(D, 0.0)
    return D


def compute_kprototypes_distance_matrix(
    X_num: np.ndarray | pd.DataFrame,
    X_cat: np.ndarray | pd.DataFrame,
    gamma: float,
    sqrt_metric: bool = True,
) -> np.ndarray:
    """Calcula a matriz de dissimilaridade mista do K-Prototypes (Slide 35 da aula).

    Fórmula base: d²(x, y) = ||x_num - y_num||² + gamma * sum(x_cat != y_cat).
    Se sqrt_metric=True (padrão), retorna sqrt(d²), preservando a escala Euclidiana.
    """
    num_arr = np.asarray(X_num, dtype=np.float64)
    sq_num = squareform(pdist(num_arr, metric="sqeuclidean"))

    cat_df = pd.DataFrame(X_cat)
    cat_mismatches = np.zeros_like(sq_num, dtype=np.float64)
    for col_name in cat_df.columns:
        codes = pd.Categorical(cat_df[col_name]).codes
        cat_mismatches += (codes[:, None] != codes[None, :]).astype(np.float64)

    combined = sq_num + float(gamma) * cat_mismatches
    np.fill_diagonal(combined, 0.0)
    if sqrt_metric:
        return np.sqrt(np.maximum(combined, 0.0))
    return combined


def compute_intra_inter_distances(
    labels: np.ndarray,
    X: np.ndarray | pd.DataFrame | None = None,
    distance_matrix: np.ndarray | None = None,
    exclude_noise: bool = True,
) -> dict[str, Any]:
    """Calcula distâncias Intra-cluster (compactação / Within) e Inter-cluster (separação / Between).

    Alinhado aos Slides 20–21 da aula (Relação Within-Between):
    - Baixo Intra (Within): clientes dentro do mesmo cluster estão próximos (alta coesão).
    - Alto Inter (Between): clusters diferentes estão bem afastados (alta separação).
    - Alta razão Inter/Intra: melhor formação estrutural dos clusters.
    """
    labels_valid, X_valid, D_valid, noise_count, noise_pct = _filter_noise(
        labels, X=X, distance_matrix=distance_matrix, exclude_noise=exclude_noise
    )
    unique_labels = np.unique(labels_valid)
    n_clusters = len(unique_labels)

    result: dict[str, Any] = {
        "n_clusters": int(n_clusters),
        "n_valid_points": int(len(labels_valid)),
        "noise_count": noise_count,
        "noise_pct": noise_pct,
        "sse_within": float("nan"),
        "intra_centroid_mean": float("nan"),
        "intra_centroid_std": float("nan"),
        "inter_centroid_mean": float("nan"),
        "inter_centroid_min": float("nan"),
        "inter_centroid_max": float("nan"),
        "ratio_centroid_inter_intra": float("nan"),
        "intra_pairwise_mean": float("nan"),
        "inter_pairwise_mean": float("nan"),
        "inter_pairwise_min_pair": float("nan"),
        "ratio_pairwise_inter_intra": float("nan"),
        "per_cluster_summary": [],
    }

    if n_clusters == 0 or len(labels_valid) == 0:
        return result

    # Matriz de distâncias par-a-par (usa pré-computada se fornecida; senão Euclidiana em X)
    if D_valid is None:
        if X_valid is None:
            raise ValueError("Forneça X ou distance_matrix.")
        D_use = squareform(pdist(X_valid, metric="euclidean"))
    else:
        D_use = D_valid

    # 1. Métricas baseadas em centróides (quando X Euclidiano está disponível)
    centroids: list[np.ndarray] = []
    if X_valid is not None:
        point_to_centroid_dists: list[np.ndarray] = []
        sse_total = 0.0
        for lbl in unique_labels:
            pts = X_valid[labels_valid == lbl]
            c = np.mean(pts, axis=0)
            centroids.append(c)
            diffs = pts - c
            sq_dists = np.sum(diffs ** 2, axis=1)
            sse_total += float(np.sum(sq_dists))
            point_to_centroid_dists.append(np.sqrt(sq_dists))

        all_c_dists = np.concatenate(point_to_centroid_dists)
        result["sse_within"] = float(sse_total)
        result["intra_centroid_mean"] = float(np.mean(all_c_dists))
        result["intra_centroid_std"] = float(np.std(all_c_dists))

        if n_clusters >= 2:
            c_mat = np.vstack(centroids)
            inter_c_dists = pdist(c_mat, metric="euclidean")
            result["inter_centroid_mean"] = float(np.mean(inter_c_dists))
            result["inter_centroid_min"] = float(np.min(inter_c_dists))
            result["inter_centroid_max"] = float(np.max(inter_c_dists))
            if result["intra_centroid_mean"] > 0:
                result["ratio_centroid_inter_intra"] = float(
                    result["inter_centroid_mean"] / result["intra_centroid_mean"]
                )

    # 2. Métricas par-a-par (funcionam para K-Means, K-Prototypes e DBSCAN de forma uniforme)
    intra_sum = 0.0
    intra_pairs = 0
    per_cluster_summary = []

    indices_by_cluster: dict[int, np.ndarray] = {}
    for idx_pos, lbl in enumerate(unique_labels):
        idx = np.where(labels_valid == lbl)[0]
        indices_by_cluster[int(lbl)] = idx
        n_c = len(idx)

        if n_c >= 2:
            sub_D = D_use[np.ix_(idx, idx)]
            # Soma triangular superior (pares i < j)
            c_pairs = n_c * (n_c - 1) // 2
            c_sum = float(np.sum(sub_D)) / 2.0
            c_intra_mean = c_sum / c_pairs
            intra_sum += c_sum
            intra_pairs += c_pairs
        else:
            c_intra_mean = 0.0

        c_centroid_intra = float("nan")
        if X_valid is not None:
            pts = X_valid[idx]
            c_centroid_intra = float(np.mean(np.linalg.norm(pts - centroids[idx_pos], axis=1)))

        per_cluster_summary.append(
            {
                "cluster": int(lbl),
                "size": int(n_c),
                "pct_valid": round(100.0 * n_c / len(labels_valid), 2),
                "intra_pairwise_mean": round(c_intra_mean, 4),
                "intra_centroid_mean": round(c_centroid_intra, 4) if not math.isnan(c_centroid_intra) else float("nan"),
            }
        )

    result["per_cluster_summary"] = per_cluster_summary
    if intra_pairs > 0:
        result["intra_pairwise_mean"] = float(intra_sum / intra_pairs)

    if n_clusters >= 2:
        inter_sum = 0.0
        inter_pairs = 0
        pair_means: list[float] = []
        lbl_list = [int(l) for l in unique_labels]
        for i in range(n_clusters):
            idx_a = indices_by_cluster[lbl_list[i]]
            for j in range(i + 1, n_clusters):
                idx_b = indices_by_cluster[lbl_list[j]]
                block = D_use[np.ix_(idx_a, idx_b)]
                b_sum = float(np.sum(block))
                b_count = len(idx_a) * len(idx_b)
                inter_sum += b_sum
                inter_pairs += b_count
                pair_means.append(b_sum / b_count)

        if inter_pairs > 0:
            result["inter_pairwise_mean"] = float(inter_sum / inter_pairs)
            result["inter_pairwise_min_pair"] = float(min(pair_means))
            if not math.isnan(result["intra_pairwise_mean"]) and result["intra_pairwise_mean"] > 0:
                result["ratio_pairwise_inter_intra"] = float(
                    result["inter_pairwise_mean"] / result["intra_pairwise_mean"]
                )

    return result


def evaluate_clustering_partition(
    labels: np.ndarray,
    X: np.ndarray | pd.DataFrame | None = None,
    inertia_or_cost: float | None = None,
    distance_matrix: np.ndarray | None = None,
    exclude_noise: bool = True,
) -> dict[str, Any]:
    """Calcula todas as métricas de avaliação para uma única partição de clusters."""
    labels_valid, X_valid, D_valid, noise_count, noise_pct = _filter_noise(
        labels, X=X, distance_matrix=distance_matrix, exclude_noise=exclude_noise
    )
    unique_labels = np.unique(labels_valid)
    n_clusters = len(unique_labels)
    n_valid = len(labels_valid)

    sil = float("nan")
    ch = float("nan")
    db = float("nan")
    bic = float("nan")

    can_score_multi = n_clusters >= 2 and n_valid > n_clusters
    if can_score_multi:
        if D_valid is not None:
            sil = float(silhouette_score(D_valid, labels_valid, metric="precomputed"))
        elif X_valid is not None:
            sil = float(silhouette_score(X_valid, labels_valid, metric="euclidean"))

        if X_valid is not None:
            ch = float(calinski_harabasz_score(X_valid, labels_valid))
            db = float(davies_bouldin_score(X_valid, labels_valid))
            bic = float(bic_score(X_valid, labels_valid, exclude_noise=False))

    dist_stats = compute_intra_inter_distances(
        labels=labels,
        X=X,
        distance_matrix=distance_matrix,
        exclude_noise=exclude_noise,
    )

    cost_val = float(inertia_or_cost) if inertia_or_cost is not None else dist_stats["sse_within"]

    return {
        "n_clusters": int(n_clusters),
        "n_valid_points": int(n_valid),
        "noise_count": noise_count,
        "noise_pct": noise_pct,
        "inertia_or_cost": cost_val,
        "silhouette": sil,
        "calinski_harabasz": ch,
        "davies_bouldin": db,
        "bic": bic,
        "intra_centroid_mean": dist_stats["intra_centroid_mean"],
        "inter_centroid_mean": dist_stats["inter_centroid_mean"],
        "inter_centroid_min": dist_stats["inter_centroid_min"],
        "ratio_centroid_inter_intra": dist_stats["ratio_centroid_inter_intra"],
        "intra_pairwise_mean": dist_stats["intra_pairwise_mean"],
        "inter_pairwise_mean": dist_stats["inter_pairwise_mean"],
        "inter_pairwise_min_pair": dist_stats["inter_pairwise_min_pair"],
        "ratio_pairwise_inter_intra": dist_stats["ratio_pairwise_inter_intra"],
    }


def vote_best_k(
    metrics_df: pd.DataFrame,
    k_col: str = "k",
    cost_col: str = "inertia_or_cost",
) -> dict[str, Any]:
    """Aplica o critério da maioria entre as 5 métricas para indicar o melhor k (Slide 7).

    Regras de otimização por métrica:
    - Elbow: joelho geométrico (máxima distância à corda em `cost_col`)
    - Silhouette: MÁXIMO
    - Calinski-Harabasz: MÁXIMO
    - Davies-Bouldin: MÍNIMO
    - BIC (convenção Mazzanti): MÁXIMO
    """
    df = metrics_df.sort_values(k_col).reset_index(drop=True)
    votes_by_metric: dict[str, int] = {}

    if cost_col in df.columns and df[cost_col].notna().sum() >= 3:
        sub = df[[k_col, cost_col]].dropna()
        elbow_k, _ = detect_elbow_k(sub[k_col].values, sub[cost_col].values)
        votes_by_metric["elbow"] = int(elbow_k)

    if "silhouette" in df.columns and df["silhouette"].notna().any():
        idx = int(df["silhouette"].idxmax())
        votes_by_metric["silhouette"] = int(df.loc[idx, k_col])

    if "calinski_harabasz" in df.columns and df["calinski_harabasz"].notna().any():
        idx = int(df["calinski_harabasz"].idxmax())
        votes_by_metric["calinski_harabasz"] = int(df.loc[idx, k_col])

    if "davies_bouldin" in df.columns and df["davies_bouldin"].notna().any():
        idx = int(df["davies_bouldin"].idxmin())
        votes_by_metric["davies_bouldin"] = int(df.loc[idx, k_col])

    if "bic" in df.columns and df["bic"].notna().any():
        idx = int(df["bic"].idxmax())
        votes_by_metric["bic"] = int(df.loc[idx, k_col])

    counts = Counter(votes_by_metric.values())
    if not counts:
        raise ValueError("Nenhuma métrica válida disponível para votação de k.")

    max_votes = max(counts.values())
    tied_ks = sorted(k for k, c in counts.items() if c == max_votes)
    is_tie = len(tied_ks) > 1

    if not is_tie:
        majority_k = tied_ks[0]
        tie_note = f"Maioria direta: k={majority_k} com {max_votes}/{len(votes_by_metric)} votos."
    else:
        # Critério de desempate transparente: maior Silhouette dentre os k empatados
        tied_sub = df[df[k_col].isin(tied_ks)].copy()
        if "silhouette" in tied_sub.columns and tied_sub["silhouette"].notna().any():
            best_row = tied_sub.loc[tied_sub["silhouette"].idxmax()]
            majority_k = int(best_row[k_col])
            tie_note = (
                f"Empate entre k={tied_ks} ({max_votes} votos cada); "
                f"desempate pela maior Silhouette -> k={majority_k} "
                f"(Silhouette={best_row['silhouette']:.4f})."
            )
        else:
            majority_k = tied_ks[0]
            tie_note = f"Empate entre k={tied_ks} ({max_votes} votos cada); escolhido menor k={majority_k}."

    return {
        "votes_by_metric": votes_by_metric,
        "vote_counts": {int(k): int(v) for k, v in sorted(counts.items())},
        "majority_k": int(majority_k),
        "max_votes": int(max_votes),
        "total_metrics_voted": int(len(votes_by_metric)),
        "is_tie": is_tie,
        "tie_resolution_note": tie_note,
    }


def run_stage2_synthetic_validation(
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Valida visual e numericamente as 5 métricas + Intra/Inter em base sintética (k_real = 4).

    Objetivo didático: demonstrar o comportamento ideal das 5 curvas antes de aplicá-las
    aos dados reais de clientes na Etapa 3.
    """
    reports_dir = Path(reports_dir)
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_syn, y_true = make_blobs(
        n_samples=600,
        centers=4,
        n_features=2,
        cluster_std=0.65,
        center_box=(-6.0, 6.0),
        random_state=42,
    )

    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X_syn)
        ev = evaluate_clustering_partition(labels=labels, X=X_syn, inertia_or_cost=km.inertia_)
        ev["k"] = k
        rows.append(ev)

    df_res = pd.DataFrame(rows)
    cols_order = [
        "k",
        "inertia_or_cost",
        "silhouette",
        "calinski_harabasz",
        "davies_bouldin",
        "bic",
        "intra_centroid_mean",
        "inter_centroid_mean",
        "ratio_centroid_inter_intra",
        "intra_pairwise_mean",
        "inter_pairwise_mean",
        "ratio_pairwise_inter_intra",
    ]
    df_res = df_res[cols_order]
    voting = vote_best_k(df_res)

    df_res.to_csv(tables_dir / "etapa2_validacao_sintetica.csv", index=False)

    # Gráfico didático com os 6 painéis (dados reais sintéticos + 5 métricas)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8))

    # Painel 1: Nuvem sintética com 4 clusters reais
    ax0 = axes[0, 0]
    palette = sns.color_palette("tab10", 4)
    for c_id in range(4):
        pts = X_syn[y_true == c_id]
        ax0.scatter(pts[:, 0], pts[:, 1], s=18, alpha=0.75, color=palette[c_id], label=f"Grupo real {c_id + 1}")
    ax0.set_title("Exemplo Controlado (4 Grupos Reais)\nAlto Between (distantes) / Baixo Within (compactos)", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Dimensão 1")
    ax0.set_ylabel("Dimensão 2")
    ax0.legend(fontsize=8, loc="best")

    metric_specs = [
        (axes[0, 1], "inertia_or_cost", "1. Elbow (Inércia / SSE)", "Procurar o 'joelho' (queda desacelera)", "elbow", "#4C78A8"),
        (axes[0, 2], "silhouette", "2. Silhouette Score", "MAIOR é melhor (ideal perto de 1)", "silhouette", "#54A24B"),
        (axes[1, 0], "calinski_harabasz", "3. Calinski-Harabasz", "MAIOR é melhor (razão Between/Within)", "calinski_harabasz", "#F58518"),
        (axes[1, 1], "davies_bouldin", "4. Davies-Bouldin", "MENOR é melhor (ideal perto de 0)", "davies_bouldin", "#E45756"),
        (axes[1, 2], "bic", "5. BIC (Referência Mazzanti)", "MAIOR é melhor (ajuste vs. parcimônia)", "bic", "#72B7B2"),
    ]

    for ax, col, title, subtitle, vote_key, color in metric_specs:
        ax.plot(df_res["k"], df_res[col], marker="o", linewidth=2.2, color=color)
        voted_k = voting["votes_by_metric"][vote_key]
        voted_val = float(df_res.loc[df_res["k"] == voted_k, col].iloc[0])
        ax.axvline(voted_k, color="#222222", linestyle="--", linewidth=1.2, alpha=0.7)
        ax.scatter([voted_k], [voted_val], color="#D62728", s=95, zorder=5, label=f"Voto: k = {voted_k}")
        ax.set_title(f"{title}\n({subtitle})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Número de clusters (k)")
        ax.set_xticks(df_res["k"].tolist())
        ax.legend(fontsize=9, loc="best")

    fig.suptitle(
        f"Etapa 2 — Validação das 5 Métricas em Exemplo Controlado (k real = 4 | Consenso: k = {voting['majority_k']}, "
        f"{voting['max_votes']}/{voting['total_metrics_voted']} votos)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig_path = figures_dir / "etapa2_validacao_metricas_sintetico.png"
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return df_res, voting, fig_path


if __name__ == "__main__":
    df_syn, vote_syn, fig_syn = run_stage2_synthetic_validation()
    print("=== VALIDAÇÃO DA ETAPA 2 (BASE SINTÉTICA k_real = 4) ===")
    print(df_syn.round(4).to_string(index=False))
    print("\nVotação das 5 métricas:", vote_syn["votes_by_metric"])
    print("Resultado:", vote_syn["tie_resolution_note"])
    print("Figura salva em:", fig_syn)
