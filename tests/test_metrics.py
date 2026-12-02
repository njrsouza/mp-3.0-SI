"""Testes automatizados da Etapa 2 — Validação das 5 métricas, votação e distâncias Intra/Inter."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

from src.metrics import (
    bic_score,
    compute_gower_distance_matrix,
    compute_intra_inter_distances,
    compute_kprototypes_distance_matrix,
    detect_elbow_k,
    evaluate_clustering_partition,
    vote_best_k,
)


def test_all_five_metrics_recover_known_k4_on_well_separated_blobs():
    X, _ = make_blobs(
        n_samples=480,
        centers=[[-5.0, -5.0], [-5.0, 5.0], [5.0, -5.0], [5.0, 5.0]],
        cluster_std=0.7,
        random_state=42,
    )
    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X)
        ev = evaluate_clustering_partition(labels=labels, X=X, inertia_or_cost=km.inertia_)
        ev["k"] = k
        rows.append(ev)

    df = pd.DataFrame(rows)
    voting = vote_best_k(df)

    assert voting["majority_k"] == 4
    assert voting["votes_by_metric"]["elbow"] == 4
    assert voting["votes_by_metric"]["silhouette"] == 4
    assert voting["votes_by_metric"]["calinski_harabasz"] == 4
    assert voting["votes_by_metric"]["davies_bouldin"] == 4
    assert voting["votes_by_metric"]["bic"] == 4


def test_intra_inter_distances_reflect_within_between_geometry():
    # Caso ideal: clusters bem compactos e distantes
    X_good, y_good = make_blobs(
        n_samples=200, centers=[[-10, 0], [10, 0]], cluster_std=0.5, random_state=7
    )
    d_good = compute_intra_inter_distances(y_good, X=X_good)

    # Caso não ideal: clusters dispersos e próximos
    X_bad, y_bad = make_blobs(
        n_samples=200, centers=[[-1.5, 0], [1.5, 0]], cluster_std=2.0, random_state=7
    )
    d_bad = compute_intra_inter_distances(y_bad, X=X_bad)

    assert d_good["intra_centroid_mean"] < d_bad["intra_centroid_mean"]
    assert d_good["inter_centroid_mean"] > d_bad["inter_centroid_mean"]
    assert d_good["ratio_centroid_inter_intra"] > d_bad["ratio_centroid_inter_intra"]
    assert d_good["ratio_pairwise_inter_intra"] > d_bad["ratio_pairwise_inter_intra"]


def test_noise_label_handling_for_dbscan_scenarios():
    X, y = make_blobs(n_samples=150, centers=3, cluster_std=0.5, random_state=1)
    y_with_noise = y.copy()
    y_with_noise[:15] = -1  # 10% de ruído

    ev = evaluate_clustering_partition(y_with_noise, X=X, exclude_noise=True)
    assert ev["n_clusters"] == 3
    assert ev["noise_count"] == 15
    assert ev["noise_pct"] == 10.0
    assert not math.isnan(ev["silhouette"])
    assert not math.isnan(ev["bic"])

    # Caso degenerado (DBSCAN encontrou apenas 1 cluster + ruído)
    y_single = np.array([0] * 120 + [-1] * 30)
    ev_single = evaluate_clustering_partition(y_single, X=X, exclude_noise=True)
    assert ev_single["n_clusters"] == 1
    assert math.isnan(ev_single["silhouette"])
    assert math.isnan(ev_single["inter_pairwise_mean"])


def test_mixed_distance_matrices_gower_and_kprototypes():
    X_num = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    X_cat = pd.DataFrame({"c1": ["A", "B", "A"], "c2": ["Sim", "Sim", "Sim"]})

    D_gower = compute_gower_distance_matrix(X_num=X_num, X_cat=X_cat)
    assert D_gower.shape == (3, 3)
    assert np.allclose(np.diag(D_gower), 0.0)
    assert np.allclose(D_gower, D_gower.T)
    assert D_gower[0, 2] == 0.0
    # Entre linha 0 e linha 1: num1=1, num2=1, c1=1, c2=0 -> média = 3/4 = 0.75
    assert np.isclose(D_gower[0, 1], 0.75)

    D_kp = compute_kprototypes_distance_matrix(X_num=X_num, X_cat=X_cat, gamma=0.5, sqrt_metric=False)
    # Entre linha 0 e 1: (1^2 + 1^2) + 0.5 * 1 = 2.5
    assert np.isclose(D_kp[0, 1], 2.5)
    assert D_kp[0, 2] == 0.0


def test_vote_best_k_handles_tie_transparently():
    df_tie = pd.DataFrame(
        {
            "k": [2, 3, 4, 5],
            "inertia_or_cost": [100.0, 50.0, 40.0, 38.0],  # elbow -> 3
            "silhouette": [0.40, 0.55, 0.60, 0.45],         # max -> 4
            "calinski_harabasz": [100, 300, 280, 200],      # max -> 3
            "davies_bouldin": [1.1, 0.7, 0.6, 0.9],         # min -> 4
            "bic": [-500, -450, -460, -430],                # max -> 5
        }
    )
    res = vote_best_k(df_tie)
    assert res["is_tie"] is True
    # Empate 3 (2 votos) vs 4 (2 votos) -> desempate pela maior Silhouette -> 4
    assert res["majority_k"] == 4
    assert "Empate" in res["tie_resolution_note"]


def test_detect_elbow_on_clear_l_curve():
    ks = [2, 3, 4, 5, 6, 7]
    costs = [500.0, 100.0, 80.0, 68.0, 60.0, 55.0]
    elbow_k, _ = detect_elbow_k(ks, costs)
    assert elbow_k == 3
    # Checagem básica de BIC retornando número finito
    X, y = make_blobs(n_samples=90, centers=3, random_state=0)
    assert np.isfinite(bic_score(X, y))
