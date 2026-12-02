"""Etapa 7: Extração de Perfis dos Clusters com Árvore de Decisão e Regras SE-ENTÃO
(Integrante 5 — Parte B).

Alinhamento teórico (Especificação MP3 Slide 8; Aula de Árvores de Decisão Slides 6, 40–48, 51):
- IMPORTANTE: A coluna `churn` CONTINUA 100% AUSENTE. A Árvore de Decisão é usada
  exclusivamente como modelo explicador (*surrogate*) tendo como alvo os rótulos
  descobertos de forma não-supervisionada (`Cluster 1`, `Cluster 2`, ...).
- Usamos os atributos na escala ORIGINAL (ex.: `mensalidade_rs`, `chamados_90d`,
  `tipo_contrato == 'Mensal'`) para que as regras SE-ENTÃO sejam diretamente legíveis.
- Combinamos **pré-poda** (`max_depth`, `min_samples_leaf`) e **pós-poda** (`ccp_alpha`,
  Cost-Complexity Pruning — Slide 48 da aula) para equilibrar alta fidelidade de
  reprodução dos clusters com regras curtas e interpretáveis.
- Extraímos as regras automaticamente em Python (tanto via `export_text` quanto via
  função recursiva limpa com suporte, cobertura % e pureza % por folha).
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
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, _tree, export_text, plot_tree

from src.data_prep import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    DEFAULT_INPUT_CSV,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPORTS_DIR,
    NUMERIC_COLS,
    assert_strictly_unsupervised,
    load_principal_cohort_unsupervised,
)


def prepare_interpretable_features(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Prepara matriz na escala original com nomes claros para regras de Árvore de Decisão."""
    assert_strictly_unsupervised(df_clean, context="decision_tree_features")
    X = df_clean[NUMERIC_COLS + BINARY_COLS].copy()
    for col in CATEGORICAL_COLS:
        dummies = pd.get_dummies(df_clean[col], prefix=col, dtype=int)
        X = pd.concat([X, dummies], axis=1)
    assert_strictly_unsupervised(X, context="decision_tree_features_encoded")
    return X


def _format_condition(feature: str, threshold: float, is_leq: bool) -> str:
    """Formata uma condição da árvore em português claro e legível."""
    # Colunas binárias ou One-Hot (limiar típico = 0.5)
    if feature in BINARY_COLS:
        return f"{feature} == {'Não' if is_leq else 'Sim'}"
    for cat_prefix in CATEGORICAL_COLS:
        if feature.startswith(f"{cat_prefix}_"):
            cat_val = feature[len(cat_prefix) + 1 :]
            return f"{cat_prefix} != '{cat_val}'" if is_leq else f"{cat_prefix} == '{cat_val}'"
    op = "<=" if is_leq else ">"
    return f"{feature} {op} {threshold:.2f}"


def extract_decision_rules(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
) -> pd.DataFrame:
    """Extrai todas as regras SE-ENTÃO (raiz -> folha) com cobertura, pureza e suporte."""
    tree = clf.tree_
    total_samples = int(tree.n_node_samples[0])
    rules: list[dict[str, Any]] = []

    def _recurse(node: int, conditions: list[tuple[str, float, bool]], depth: int) -> None:
        if tree.feature[node] != _tree.TREE_UNDEFINED:
            feat = feature_names[int(tree.feature[node])]
            thr = float(tree.threshold[node])
            _recurse(int(tree.children_left[node]), conditions + [(feat, thr, True)], depth + 1)
            _recurse(int(tree.children_right[node]), conditions + [(feat, thr, False)], depth + 1)
        else:
            # Nó folha: simplifica condições redundantes na mesma variável numérica
            values = tree.value[node][0]
            # Nota: em sklearn >= 1.4, tree.value armazena proporções ou contagens dependendo do peso
            n_leaf = int(tree.n_node_samples[node])
            if np.isclose(np.sum(values), 1.0, atol=1e-5):
                probs = values
                counts = np.round(values * n_leaf).astype(int)
            else:
                counts = np.round(values).astype(int)
                probs = counts / max(np.sum(counts), 1)

            pred_idx = int(np.argmax(probs))
            pred_class = class_names[pred_idx]
            purity = float(probs[pred_idx]) * 100.0
            coverage = 100.0 * n_leaf / max(total_samples, 1)

            # Simplificação limpa de condições repetidas na mesma feature numérica
            formatted_conds: list[str] = []
            seen_bounds: dict[str, list[float | None]] = {}
            other_conds: list[str] = []

            for feat, thr, is_leq in conditions:
                is_discrete = feat in BINARY_COLS or any(feat.startswith(f"{p}_") for p in CATEGORICAL_COLS)
                if is_discrete:
                    c_str = _format_condition(feat, thr, is_leq)
                    if c_str not in other_conds:
                        other_conds.append(c_str)
                else:
                    if feat not in seen_bounds:
                        seen_bounds[feat] = [None, None]  # [lower_gt, upper_leq]
                    if is_leq:
                        cur = seen_bounds[feat][1]
                        seen_bounds[feat][1] = thr if cur is None else min(cur, thr)
                    else:
                        cur = seen_bounds[feat][0]
                        seen_bounds[feat][0] = thr if cur is None else max(cur, thr)

            for feat, (low, high) in seen_bounds.items():
                if low is not None and high is not None:
                    formatted_conds.append(f"{low:.2f} < {feat} <= {high:.2f}")
                elif low is not None:
                    formatted_conds.append(f"{feat} > {low:.2f}")
                elif high is not None:
                    formatted_conds.append(f"{feat} <= {high:.2f}")
            formatted_conds.extend(other_conds)

            se_txt = " E ".join(formatted_conds) if formatted_conds else "(Raiz — todos os clientes)"
            regra_completa = f"SE {se_txt} ENTÃO {pred_class}"

            dist_dict = {class_names[i]: int(counts[i]) for i in range(len(class_names))}
            rules.append(
                {
                    "cluster_predito": pred_class,
                    "profundidade": int(depth),
                    "n_clientes": n_leaf,
                    "cobertura_pct": round(coverage, 2),
                    "pureza_pct": round(purity, 2),
                    "condicoes_se": se_txt,
                    "regra_se_entao": regra_completa,
                    "distribuicao_folha": json.dumps(dist_dict, ensure_ascii=False),
                }
            )

    _recurse(0, [], 0)
    df_rules = pd.DataFrame(rules)
    df_rules = df_rules.sort_values(
        by=["cluster_predito", "n_clientes"], ascending=[True, False]
    ).reset_index(drop=True)
    df_rules.insert(0, "regra_id", [f"R{i + 1:02d}" for i in range(len(df_rules))])
    return df_rules


def fit_and_prune_surrogate_tree(
    X: pd.DataFrame,
    y_labels: np.ndarray,
    class_names: list[str],
    max_leaves_interpretable: int = 12,
    random_state: int = 42,
) -> dict[str, Any]:
    """Ajusta árvore completa vs pré-poda + pós-poda (ccp_alpha) e seleciona modelo interpretável."""
    assert_strictly_unsupervised(X, context="fit_and_prune_surrogate_tree")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # 1. Árvore sem poda (baseline de overfitting / memorização)
    dt_full = DecisionTreeClassifier(criterion="gini", random_state=random_state)
    dt_full.fit(X, y_labels)
    cv_full = cross_val_score(dt_full, X, y_labels, cv=cv, scoring="accuracy")

    # 2. Varredura combinada de pré-poda (max_depth) + pós-poda (ccp_alpha)
    pruning_rows: list[dict[str, Any]] = [
        {
            "config": "Sem poda (completa)",
            "max_depth": None,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
            "n_leaves": int(dt_full.get_n_leaves()),
            "depth_real": int(dt_full.get_depth()),
            "train_acc": round(float(accuracy_score(y_labels, dt_full.predict(X))), 4),
            "cv_acc_mean": round(float(cv_full.mean()), 4),
            "cv_acc_std": round(float(cv_full.std()), 4),
            "train_f1_macro": round(float(f1_score(y_labels, dt_full.predict(X), average="macro")), 4),
        }
    ]

    # Caminho de pós-poda ccp_alpha a partir de uma árvore com pré-poda leve (max_depth=6, min_samples_leaf=30)
    base_pre = DecisionTreeClassifier(
        criterion="gini", max_depth=6, min_samples_leaf=30, random_state=random_state
    )
    path = base_pre.cost_complexity_pruning_path(X, y_labels)
    raw_alphas = np.unique(np.maximum(path.ccp_alphas, 0.0))
    # Seleciona até 15 alphas representativos espalhados ao longo do caminho
    if len(raw_alphas) > 15:
        idxs = np.linspace(0, len(raw_alphas) - 1, 15, dtype=int)
        candidate_alphas = sorted(set(float(raw_alphas[i]) for i in idxs))
    else:
        candidate_alphas = [float(a) for a in raw_alphas]

    models_store: list[tuple[dict[str, Any], DecisionTreeClassifier]] = []

    # Pré-poda pura (max_depth 2..5)
    for depth in [2, 3, 4, 5]:
        clf = DecisionTreeClassifier(
            criterion="gini",
            max_depth=depth,
            min_samples_leaf=30,
            ccp_alpha=0.0,
            random_state=random_state,
        )
        clf.fit(X, y_labels)
        cv_s = cross_val_score(clf, X, y_labels, cv=cv, scoring="accuracy")
        preds = clf.predict(X)
        row = {
            "config": f"Pré-poda (depth={depth})",
            "max_depth": depth,
            "min_samples_leaf": 30,
            "ccp_alpha": 0.0,
            "n_leaves": int(clf.get_n_leaves()),
            "depth_real": int(clf.get_depth()),
            "train_acc": round(float(accuracy_score(y_labels, preds)), 4),
            "cv_acc_mean": round(float(cv_s.mean()), 4),
            "cv_acc_std": round(float(cv_s.std()), 4),
            "train_f1_macro": round(float(f1_score(y_labels, preds, average="macro")), 4),
        }
        pruning_rows.append(row)
        models_store.append((row, clf))

    # Pré-poda (depth=6, min_leaf=30) + Pós-poda (ccp_alpha)
    for alpha in candidate_alphas:
        clf = DecisionTreeClassifier(
            criterion="gini",
            max_depth=6,
            min_samples_leaf=30,
            ccp_alpha=alpha,
            random_state=random_state,
        )
        clf.fit(X, y_labels)
        n_l = int(clf.get_n_leaves())
        if n_l < 2:
            continue
        cv_s = cross_val_score(clf, X, y_labels, cv=cv, scoring="accuracy")
        preds = clf.predict(X)
        row = {
            "config": f"Pré+Pós (alpha={alpha:.4f})",
            "max_depth": 6,
            "min_samples_leaf": 30,
            "ccp_alpha": round(alpha, 6),
            "n_leaves": n_l,
            "depth_real": int(clf.get_depth()),
            "train_acc": round(float(accuracy_score(y_labels, preds)), 4),
            "cv_acc_mean": round(float(cv_s.mean()), 4),
            "cv_acc_std": round(float(cv_s.std()), 4),
            "train_f1_macro": round(float(f1_score(y_labels, preds, average="macro")), 4),
        }
        pruning_rows.append(row)
        models_store.append((row, clf))

    pruning_df = pd.DataFrame(pruning_rows).drop_duplicates(
        subset=["n_leaves", "depth_real", "cv_acc_mean"]
    ).sort_values(["n_leaves", "cv_acc_mean"], ascending=[True, False]).reset_index(drop=True)

    # Seleciona a melhor árvore interpretável: n_leaves <= max_leaves_interpretable com maior CV accuracy
    # (preferindo menor número de folhas se empatar dentro de 0.5 p.p.)
    interp_pool = [(r, m) for r, m in models_store if 2 <= r["n_leaves"] <= max_leaves_interpretable and r["depth_real"] <= 4]
    if not interp_pool:
        interp_pool = [(r, m) for r, m in models_store if r["n_leaves"] >= 2]

    max_interp_acc = max(r["cv_acc_mean"] for r, _ in interp_pool)
    near_best = [(r, m) for r, m in interp_pool if r["cv_acc_mean"] >= max_interp_acc - 0.008]
    # Entre as quase-ótimas (<= 0.8 p.p. da melhor), escolhe a mais enxuta (Navalha de Occam — Slide 38!)
    selected_row, selected_clf = min(near_best, key=lambda pair: (pair[0]["n_leaves"], -pair[0]["cv_acc_mean"]))

    rules_df = extract_decision_rules(selected_clf, list(X.columns), class_names)
    tree_text = export_text(selected_clf, feature_names=list(X.columns), decimals=2)

    importances = pd.DataFrame(
        {"variavel": list(X.columns), "importancia_gini": selected_clf.feature_importances_}
    ).sort_values("importancia_gini", ascending=False).reset_index(drop=True)

    return {
        "full_tree_stats": pruning_rows[0],
        "selected_tree_stats": selected_row,
        "pruning_curve": pruning_df,
        "selected_clf": selected_clf,
        "rules_df": rules_df,
        "tree_text": tree_text,
        "importances_df": importances,
    }


def _plot_pruning_tradeoff(
    kp_curve: pd.DataFrame,
    kp_sel: dict[str, Any],
    km_curve: pd.DataFrame,
    km_sel: dict[str, Any],
    out_path: Path,
) -> None:
    """Plota trade-off de poda (nº de folhas vs. fidelidade CV) para K-Prototypes e K-Means."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    for ax, curve, sel, title, color in [
        (axes[0], kp_curve, kp_sel, "Árvore Explicadora — K-Prototypes", "#2CA02C"),
        (axes[1], km_curve, km_sel, "Árvore Explicadora — K-Means Numérico", "#1F77B4"),
    ]:
        # Para cada nº de folhas, mantém a melhor configuração (evita zigue-zague entre pré-poda e pós-poda)
        sub = (
            curve[curve["n_leaves"] <= 35]
            .sort_values("cv_acc_mean", ascending=False)
            .drop_duplicates(subset=["n_leaves"])
            .sort_values("n_leaves")
        )
        ax.plot(sub["n_leaves"], sub["train_acc"] * 100, marker="s", linestyle="--", alpha=0.65, color="#7F7F7F", label="Fidelidade Treino (%)")
        ax.plot(sub["n_leaves"], sub["cv_acc_mean"] * 100, marker="o", linewidth=2.3, color=color, label="Fidelidade CV 5-fold (%)")
        ax.scatter(
            [sel["n_leaves"]],
            [sel["cv_acc_mean"] * 100],
            s=130,
            color="#D62728",
            zorder=6,
            label=f"Selecionada: {sel['n_leaves']} folhas (CV={sel['cv_acc_mean']*100:.1f}%)",
        )
        ax.axvline(sel["n_leaves"], color="#D62728", linestyle=":", linewidth=1.2)
        ax.set_xlabel("Número de folhas (= número de regras SE-ENTÃO)")
        ax.set_ylabel("Fidelidade na reprodução dos clusters (%)")
        ax.set_title(f"{title}\n(Pré-poda + Pós-poda ccp_alpha — Navalha de Occam)", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle(
        "Etapa 7 — Trade-off da Poda: Fidelidade vs. Simplicidade das Regras dos Clusters",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_decision_tree_diagram(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    title: str,
    out_path: Path,
) -> None:
    """Plota o diagrama visual limpo da árvore podada."""
    depth = clf.get_depth()
    n_leaves = clf.get_n_leaves()
    fig_w = max(14, min(22, n_leaves * 2.1))
    fig_h = max(6.5, min(11, depth * 2.3 + 2.0))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        proportion=True,
        precision=2,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importances(
    imp_kp: pd.DataFrame,
    imp_km: pd.DataFrame,
    imp_db: pd.DataFrame,
    out_path: Path,
) -> None:
    """Compara importância Gini das variáveis na explicação dos clusters de cada algoritmo."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    for ax, df_imp, title, color in [
        (axes[0], imp_km, "K-Means Numérico\n(Variáveis que definem os clusters)", "#1F77B4"),
        (axes[1], imp_kp, "K-Prototypes (Misto)\n(Variáveis que definem os clusters)", "#2CA02C"),
        (axes[2], imp_db, "DBSCAN (Misto Gower)\n(Variáveis que definem clusters/ruído)", "#E45756"),
    ]:
        top = df_imp[df_imp["importancia_gini"] > 0.005].head(8).iloc[::-1]
        bars = ax.barh(top["variavel"], top["importancia_gini"] * 100, color=color, alpha=0.9)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)
        ax.set_xlim(0, max(top["importancia_gini"].max() * 125, 25))
        ax.set_xlabel("Importância Gini (%)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "Etapa 7 — Quais Variáveis Mais Definem os Clusters em Cada Algoritmo? (Importância Gini)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_stage7_decision_rules(
    input_csv: Path | str = DEFAULT_INPUT_CSV,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """Executa integralmente a Etapa 7: árvores explicadoras, poda e extração de regras SE-ENTÃO."""
    processed_dir = Path(processed_dir)
    reports_dir = Path(reports_dir)
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_clean, _ = load_principal_cohort_unsupervised(input_csv)
    X_interp = prepare_interpretable_features(df_clean)

    lbl_km = pd.read_csv(processed_dir / "labels_kmeans.csv")["kmeans_numeric_cluster"].to_numpy(int)
    lbl_kp = pd.read_csv(processed_dir / "labels_kprototypes.csv")["kprototypes_cluster"].to_numpy(int)
    lbl_db_gower = pd.read_csv(processed_dir / "labels_dbscan.csv")["dbscan_gower_cluster"].to_numpy(int)
    lbl_db_out = pd.read_csv(processed_dir / "labels_dbscan.csv")["dbscan_numeric_outliers_cluster"].to_numpy(int)

    # 1. K-Prototypes
    kp_classes = [f"Cluster {c + 1}" for c in sorted(np.unique(lbl_kp))]
    kp_res = fit_and_prune_surrogate_tree(X_interp, lbl_kp, kp_classes, max_leaves_interpretable=10)
    kp_res["rules_df"].to_csv(tables_dir / "etapa7_regras_kprototypes.csv", index=False)
    kp_res["pruning_curve"].to_csv(tables_dir / "etapa7_poda_kprototypes.csv", index=False)
    kp_res["importances_df"].to_csv(tables_dir / "etapa7_importancia_kprototypes.csv", index=False)

    # 2. K-Means Numérico
    km_classes = [f"Cluster {c + 1}" for c in sorted(np.unique(lbl_km))]
    km_res = fit_and_prune_surrogate_tree(X_interp, lbl_km, km_classes, max_leaves_interpretable=8)
    km_res["rules_df"].to_csv(tables_dir / "etapa7_regras_kmeans.csv", index=False)
    km_res["pruning_curve"].to_csv(tables_dir / "etapa7_poda_kmeans.csv", index=False)
    km_res["importances_df"].to_csv(tables_dir / "etapa7_importancia_kmeans.csv", index=False)

    # 3. DBSCAN Misto Gower (mantém rótulo Ruído (-1) + clusters)
    db_unique = sorted(np.unique(lbl_db_gower))
    db_map = {old: idx for idx, old in enumerate(db_unique)}
    y_db_enc = np.array([db_map[v] for v in lbl_db_gower], dtype=int)
    db_classes = ["Ruído (-1)" if c == -1 else f"Cluster {c + 1}" for c in db_unique]
    db_res = fit_and_prune_surrogate_tree(
        X_interp, y_db_enc, db_classes, max_leaves_interpretable=max(10, len(db_classes) + 3)
    )
    db_res["rules_df"].to_csv(tables_dir / "etapa7_regras_dbscan_gower.csv", index=False)
    db_res["importances_df"].to_csv(tables_dir / "etapa7_importancia_dbscan.csv", index=False)

    # 4. DBSCAN Detector de Outliers 6D (Binário: Denso vs Ruído -1)
    y_out_bin = (lbl_db_out == -1).astype(int)
    db_out_res = None
    if len(np.unique(y_out_bin)) == 2 and int(y_out_bin.sum()) >= 30:
        db_out_res = fit_and_prune_surrogate_tree(
            X_interp, y_out_bin, ["Cluster Denso", "Outlier / Ruído (-1)"], max_leaves_interpretable=8
        )
        db_out_res["rules_df"].to_csv(tables_dir / "etapa7_regras_dbscan_outliers_6d.csv", index=False)

    # Salva árvore em texto estilo export_text (Slide 8)
    txt_out = processed_dir / "etapa7_export_text_arvores.txt"
    with open(txt_out, "w", encoding="utf-8") as f:
        f.write("=== ÁRVORE DE DECISÃO EXPLICADORA — K-PROTOTYPES ===\n")
        f.write(kp_res["tree_text"])
        f.write("\n\n=== ÁRVORE DE DECISÃO EXPLICADORA — K-MEANS NUMÉRICO ===\n")
        f.write(km_res["tree_text"])
        f.write("\n\n=== ÁRVORE DE DECISÃO EXPLICADORA — DBSCAN MISTO GOWER ===\n")
        f.write(db_res["tree_text"])

    # Gera figuras
    _plot_pruning_tradeoff(
        kp_res["pruning_curve"],
        kp_res["selected_tree_stats"],
        km_res["pruning_curve"],
        km_res["selected_tree_stats"],
        figures_dir / "etapa7_poda_fidelidade_vs_folhas.png",
    )
    _plot_decision_tree_diagram(
        kp_res["selected_clf"],
        list(X_interp.columns),
        kp_classes,
        title=(
            f"Etapa 7 — Árvore de Decisão Podada para Perfis do K-Prototypes\n"
            f"({kp_res['selected_tree_stats']['n_leaves']} folhas | Fidelidade CV = "
            f"{kp_res['selected_tree_stats']['cv_acc_mean']*100:.1f}% | Sem usar 'churn')"
        ),
        out_path=figures_dir / "etapa7_arvore_kprototypes.png",
    )
    _plot_decision_tree_diagram(
        km_res["selected_clf"],
        list(X_interp.columns),
        km_classes,
        title=(
            f"Etapa 7 — Árvore de Decisão Podada para Perfis do K-Means Numérico\n"
            f"({km_res['selected_tree_stats']['n_leaves']} folhas | Fidelidade CV = "
            f"{km_res['selected_tree_stats']['cv_acc_mean']*100:.1f}% | Sem usar 'churn')"
        ),
        out_path=figures_dir / "etapa7_arvore_kmeans.png",
    )
    _plot_feature_importances(
        kp_res["importances_df"],
        km_res["importances_df"],
        db_res["importances_df"],
        figures_dir / "etapa7_importancia_variaveis.png",
    )

    summary = {
        "kprototypes_tree": {
            "full_tree": kp_res["full_tree_stats"],
            "selected_tree": kp_res["selected_tree_stats"],
            "n_rules": int(len(kp_res["rules_df"])),
            "top_features": kp_res["importances_df"].head(5).to_dict(orient="records"),
            "rules": kp_res["rules_df"].to_dict(orient="records"),
        },
        "kmeans_tree": {
            "full_tree": km_res["full_tree_stats"],
            "selected_tree": km_res["selected_tree_stats"],
            "n_rules": int(len(km_res["rules_df"])),
            "top_features": km_res["importances_df"].head(5).to_dict(orient="records"),
            "rules": km_res["rules_df"].to_dict(orient="records"),
        },
        "dbscan_gower_tree": {
            "full_tree": db_res["full_tree_stats"],
            "selected_tree": db_res["selected_tree_stats"],
            "n_rules": int(len(db_res["rules_df"])),
            "top_features": db_res["importances_df"].head(5).to_dict(orient="records"),
            "rules": db_res["rules_df"].to_dict(orient="records"),
        },
        "dbscan_outliers_tree": (
            {
                "selected_tree": db_out_res["selected_tree_stats"],
                "rules": db_out_res["rules_df"].to_dict(orient="records"),
            }
            if db_out_res is not None
            else None
        ),
    }

    with open(processed_dir / "stage7_decision_rules_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    res = run_stage7_decision_rules()
    print("=== ETAPA 7 (ÁRVORE DE DECISÃO & REGRAS SE-ENTÃO) CONCLUÍDA ===")
    for key in ["kprototypes_tree", "kmeans_tree", "dbscan_gower_tree"]:
        sel = res[key]["selected_tree"]
        full = res[key]["full_tree"]
        print(
            f"\n[{key}] Sem poda: {full['n_leaves']} folhas (CV={full['cv_acc_mean']*100:.1f}%) -> "
            f"Podada: {sel['n_leaves']} folhas, depth={sel['depth_real']} (CV={sel['cv_acc_mean']*100:.1f}%)"
        )
        for r in res[key]["rules"][:5]:
            print(f"  {r['regra_id']} ({r['n_clientes']} cli, {r['cobertura_pct']}%, pureza {r['pureza_pct']}%): {r['regra_se_entao']}")
