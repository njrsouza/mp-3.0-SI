"""Testes automatizados da Etapa 5 — DBSCAN, k-distance plot e grade (eps, min_samples)."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_blobs

from src.dbscan_exp import compute_k_distances, run_dbscan_grid, select_best_dbscan_row


def test_compute_k_distances_is_monotonic_and_positive():
    X, _ = make_blobs(n_samples=200, centers=3, cluster_std=0.5, random_state=42)
    k_dists, eps_elbow = compute_k_distances(X=X, k=6)
    assert len(k_dists) == 200
    assert np.all(np.diff(k_dists) >= -1e-12)
    assert eps_elbow > 0
    assert k_dists[0] <= eps_elbow <= k_dists[-1]


def test_run_dbscan_grid_recovers_blobs_and_selects_non_degenerate():
    X, _ = make_blobs(n_samples=300, centers=[[-6, 0], [0, 6], [6, 0]], cluster_std=0.6, random_state=7)
    grid_df, labels_store = run_dbscan_grid(
        eps_values=[0.5, 1.0, 1.5, 2.5],
        min_samples_values=[5, 10],
        X_eval=X,
        X_fit=X,
        scenario_name="synthetic_blobs",
    )
    assert len(grid_df) == 8
    best, note = select_best_dbscan_row(grid_df)
    assert best is not None
    assert int(best["n_clusters"]) == 3
    assert best["silhouette"] > 0.7
    assert "Configuração não-degenerada" in note
    key = (round(float(best["eps"]), 4), int(best["min_samples"]))
    assert len(labels_store[key]) == 300
