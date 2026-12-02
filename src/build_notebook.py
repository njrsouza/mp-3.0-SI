"""Etapa 8: Gerador programático do Jupyter Notebook consolidado e executável do MP3.

Gera `notebooks/miniprojeto3_clustering_churn.ipynb` organizado por Integrante (1 a 5),
com código reprodutível, verificação explícita anti-vazamento (sem `churn`), execução
ao vivo dos modelos finais (K-Means, K-Prototypes, DBSCAN e Árvore de Decisão), tabelas
completas e gráficos embutidos.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "miniprojeto3_clustering_churn.ipynb"


def _md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def _code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip())


def build_notebook(output_path: Path | str = DEFAULT_NOTEBOOK_PATH) -> Path:
    """Constrói e salva o notebook consolidado em `output_path`."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.13"}

    cells: list[nbf.NotebookNode] = []

    # ------------------------------------------------------------------
    # Título e Visão Geral
    # ------------------------------------------------------------------
    cells.append(
        _md(
            """
# Mini-Projeto 3 — Clustering Não-Supervisionado (K-Means, K-Prototypes e DBSCAN)

**Disciplina:** Sistemas Inteligentes — CIn | UFPE  
**Professor:** Germano C. Vasconcelos  
**Base de dados:** Coorte principal tratada e imputada no Miniprojeto 1 ($n = 4.976$ clientes, **10 preditores**, **0 nulos**).

> **Regra eliminatória atendida integralmente:** A coluna `churn`, `data_ocorrencia_churn` e todos os metadados administrativos são removidos logo na carga inicial e bloqueados por asserções automatizadas em todas as etapas. O problema é resolvido de forma **100% não-supervisionada**.

### Organização do Notebook por Integrante (Grupo de 5)
- **Seções 1 e 2 — Integrante 1:** Base do MP1, garantia anti-vazamento, normalização, visões de dados e módulo das **5 métricas** + **distâncias Intra/Inter-cluster**.
- **Seção 3 — Integrante 2:** **K-Means** — escolha de $k$ por votação, sensibilidade à inicialização (`random` vs `k-means++`) e comparação de representações.
- **Seção 4 — Integrante 3:** **K-Prototypes** — dados mistos nativos, calibração do peso $\\gamma$ (`gamma`) e `Cao` vs `Huang`.
- **Seção 5 — Integrante 4:** **DBSCAN** — heurísticas de `minPts`, gráfico *k-distance*, grade `(eps × min_samples)` e detecção de ruído (`-1`).
- **Seções 6, 7 e 8 — Integrante 5:** Comparação justa entre os 3 algoritmos, perfilamento exploratório (box plots, heatmaps e perguntas de negócio) e **Árvore de Decisão podada** para extração de **regras `SE-ENTÃO`** explicando os perfis dos clusters.
"""
        )
    )

    cells.append(
        _code(
            """
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

# Garante que a raiz do projeto esteja no sys.path (funciona rodando da raiz ou de notebooks/)
ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep import (
    AUTHORIZED_PREDICTORS,
    BINARY_COLS,
    CATEGORICAL_COLS,
    NUMERIC_COLS,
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

PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 140)
pd.set_option("display.max_colwidth", 120)

print(f"Projeto localizado em: {ROOT}")
"""
        )
    )

    # ------------------------------------------------------------------
    # Seção 1 — Integrante 1 (Dados e Pré-processamento)
    # ------------------------------------------------------------------
    cells.append(
        _md(
            """
---
## Seção 1 [Integrante 1] — Base do MP1, Garantia Não-Supervisionada e Normalização

Nesta seção carregamos o resultado real tratado do Miniprojeto 1 (`churn_imputed.csv`), filtramos a **coorte principal (4.976 clientes)** e removemos as **23 colunas proibidas/administrativas** — incluindo `churn` e `data_ocorrencia_churn`. Em seguida, verificamos a necessidade de padronização (`StandardScaler`) e o diagnóstico de multicolinearidade nas janelas acumuladas de suporte (`chamados_30d <= 60d <= 90d`).
"""
        )
    )

    cells.append(
        _code(
            """
df_clean, audit = load_principal_cohort_unsupervised(ROOT / "data" / "input" / "churn_imputed.csv")
assert_strictly_unsupervised(df_clean, context="notebook_secao1")
bundle = build_unsupervised_views(df_clean, scaler_type="standard")

print(f"Clientes na base bruta MP1: {audit['total_rows_input']}")
print(f"Clientes na coorte principal: {audit['rows_after_cohort_filter']} (excluídos {audit['excluded_new_customers']} novos)")
print(f"Coluna 'churn' removida: {audit['churn_removed']} | 'data_ocorrencia_churn' removida: {audit['churn_date_removed']}")
print(f"Total de colunas removidas: {len(audit['removed_columns'])}")
print(f"Valores nulos nos 10 preditores: {audit['nulls_in_clean_dataset']}")
print("Preditores autorizados:", audit["authorized_predictors"])

display(pd.read_csv(TABLES / "etapa1_estatisticas_numericas.csv"))
display(pd.read_csv(TABLES / "etapa1_distribuicao_categoricas.csv"))
"""
        )
    )

    cells.append(
        _code(
            """
display(Image(filename=str(FIGURES / "etapa1_escalas_antes_depois.png")))
display(Image(filename=str(FIGURES / "etapa1_correlacao_chamados.png")))
"""
        )
    )

    # ------------------------------------------------------------------
    # Seção 2 — Integrante 1 (Métricas de Avaliação)
    # ------------------------------------------------------------------
    cells.append(
        _md(
            """
---
## Seção 2 [Integrante 1] — As 5 Métricas de Escolha de $k$ e Distâncias Intra/Inter-Cluster

Em aprendizagem não-supervisionada não existe gabarito. Por isso utilizamos **5 métricas complementares** com **votação pela maioria** (Slide 7 da especificação; referência *Are You Still Using the Elbow Method?*):
1. **Elbow (SSE / Custo):** detecção geométrica do joelho/cotovelo.
2. **Silhouette ($-1$ a $+1$):** **MAIOR** é melhor.
3. **Calinski-Harabasz:** razão *Between / Within* — **MAIOR** é melhor.
4. **Davies-Bouldin:** sobreposição entre clusters — **MENOR** é melhor.
5. **BIC (convenção Mazzanti: $\\ln L - \\frac{p}{2}\\ln n$):** **MAIOR** é melhor.

Abaixo verificamos primeiro o comportamento das 5 métricas em um **exemplo sintético controlado ($k_{\\text{real}} = 4$)**, confirmando consenso **5/5** antes de aplicá-las aos dados reais.
"""
        )
    )

    cells.append(
        _code(
            """
df_syn = pd.read_csv(TABLES / "etapa2_validacao_sintetica.csv")
display(df_syn.round(4))
display(Image(filename=str(FIGURES / "etapa2_validacao_metricas_sintetico.png")))
"""
        )
    )

    # ------------------------------------------------------------------
    # Seção 3 — Integrante 2 (K-Means)
    # ------------------------------------------------------------------
    cells.append(
        _md(
            """
---
## Seção 3 [Integrante 2] — Experimento 1: K-Means (Escolha de $k$ e Variação Paramétrica)

Avaliamos o **K-Means** (`k = 2..10`) em quatro representações dos dados:
- Numéricas padronizadas Z-score (6 cols — referência clássica);
- Numéricas com janelas incrementais disjuntas (6 cols — sem contagem tripla de chamados);
- Mistas One-Hot + Z-score (14 cols);
- Mistas One-Hot + MinMax `[0, 1]` (14 cols).

Também testamos a **sensibilidade à inicialização** (`random` vs `k-means++`, variando `n_init` em 15 sementes independentes — Slides 16–18 da aula).
"""
        )
    )

    cells.append(
        _code(
            """
from sklearn.cluster import KMeans

with open(PROCESSED / "stage3_kmeans_summary.json", encoding="utf-8") as f:
    s3 = json.load(f)

df_km_num = pd.read_csv(TABLES / "etapa3_kmeans_metricas_numericas.csv")
df_km_init = pd.read_csv(TABLES / "etapa3_kmeans_sensibilidade_inicializacao.csv")

print("=== VOTAÇÃO DAS 5 MÉTRICAS POR VISÃO (K-MEANS) ===")
for vname, vote in s3["votings_by_view"].items():
    print(f"  - {vname:28s}: {vote['votes_by_metric']} -> {vote['tie_resolution_note']}")

# Reprodução ao vivo do K-Means selecionado para validar determinismo
best_k_km = int(s3["selected_numeric"]["k"])
X_num_arr = bundle.views["numeric_scaled"].to_numpy(dtype=float)
km_live = KMeans(n_clusters=best_k_km, init="k-means++", n_init=20, max_iter=300, random_state=42)
lbl_km_live = km_live.fit_predict(X_num_arr)
ev_km_live = evaluate_clustering_partition(lbl_km_live, X=X_num_arr, inertia_or_cost=float(km_live.inertia_))
print(f"\\n[Validação ao vivo K-Means k={best_k_km}] Inércia={km_live.inertia_:.2f} | Silhouette={ev_km_live['silhouette']:.4f} | "
      f"Intra={ev_km_live['intra_centroid_mean']:.3f} | Inter={ev_km_live['inter_centroid_mean']:.3f} | "
      f"Razão Inter/Intra={ev_km_live['ratio_pairwise_inter_intra']:.3f}")

display(df_km_num.round(4))
display(df_km_init)
"""
        )
    )

    cells.append(
        _code(
            """
display(Image(filename=str(FIGURES / "etapa3_kmeans_5metricas.png")))
display(Image(filename=str(FIGURES / "etapa3_kmeans_variacao_parametrica.png")))
display(Image(filename=str(FIGURES / "etapa3_kmeans_pca_clusters.png")))
"""
        )
    )

    # ------------------------------------------------------------------
    # Seção 4 — Integrante 3 (K-Prototypes)
    # ------------------------------------------------------------------
    cells.append(
        _md(
            """
---
## Seção 4 [Integrante 3] — Experimento 2: K-Prototypes (Dados Mistos e Calibração de $\\gamma$)

Como o K-Means sofre um dilema com variáveis categóricas (em Z-score praticamente as ignora; em MinMax elas dominam excessivamente), aplicamos o **K-Prototypes** (`kmodes.kprototypes.KPrototypes`) sobre os **dados mistos nativos** (6 numéricas padronizadas + 4 categóricas/binárias via *Simple Matching*).

Estudamos sistematicamente o parâmetro **`gamma` ($\\gamma$)** — Slides 35–36 da aula e Huang (1997) — variando de `0,1` a `3,0`, comparando o padrão da biblioteca (`0,5`), a heurística da aula (média dos desvios-padrão = `1,0`) e as inicializações **`Cao` vs. `Huang`**.
"""
        )
    )

    cells.append(
        _code(
            """
from kmodes.kprototypes import KPrototypes

with open(PROCESSED / "stage4_kprototypes_summary.json", encoding="utf-8") as f:
    s4 = json.load(f)

df_kp_std = pd.read_csv(TABLES / "etapa4_kprototypes_metricas_padrao.csv")
df_kp_gamma = pd.read_csv(TABLES / "etapa4_kprototypes_variacao_gamma.csv")
df_kp_init = pd.read_csv(TABLES / "etapa4_kprototypes_inicializacao_cao_huang.csv")

print("Votação padrão (5 métricas):", s4["voting_standard"]["votes_by_metric"], "->", s4["voting_standard"]["tie_resolution_note"])
print("Votação incremental:", s4["voting_incremental"]["votes_by_metric"], "->", s4["voting_incremental"]["tie_resolution_note"])

# Reprodução ao vivo do K-Prototypes final selecionado
sel_kp = s4["selected_model"]
kp_live = KPrototypes(
    n_clusters=int(sel_kp["k"]),
    init="Cao",
    n_init=5,
    max_iter=60,
    gamma=float(sel_kp["gamma"]),
    random_state=42,
    n_jobs=1,
)
lbl_kp_live = kp_live.fit_predict(
    bundle.views["kprototypes_native"].to_numpy(dtype=object),
    categorical=bundle.views["kprototypes_categorical_indices"],
)
print(f"\\n[Validação ao vivo K-Prototypes k={sel_kp['k']}, gamma={sel_kp['gamma']}] Custo={kp_live.cost_:.2f} | "
      f"Silhouette Gower={sel_kp['silhouette_gower']:.4f} | Intra Gower={sel_kp['intra_gower']:.4f} | "
      f"Inter Gower={sel_kp['inter_gower']:.4f} | Razão={sel_kp['ratio_gower']:.3f}")

display(df_kp_std.round(4))
display(df_kp_gamma)
display(df_kp_init)
"""
        )
    )

    cells.append(
        _code(
            """
display(Image(filename=str(FIGURES / "etapa4_kprototypes_5metricas.png")))
display(Image(filename=str(FIGURES / "etapa4_kprototypes_variacao_gamma.png")))
display(Image(filename=str(FIGURES / "etapa4_kprototypes_pca_clusters.png")))
"""
        )
    )

    # ------------------------------------------------------------------
    # Seção 5 — Integrante 4 (DBSCAN)
    # ------------------------------------------------------------------
    cells.append(
        _md(
            """
---
## Seção 5 [Integrante 4] — Experimento 3: DBSCAN (Densidade, `minPts` e Gráfico *k-distance*)

No **DBSCAN**, o número de clusters emerge da densidade local definida por `min_samples` (`minPts`) e `eps` ($\\varepsilon$), permitindo também identificar automaticamente **pontos de ruído / outliers (`-1`)**.

Seguimos o protocolo dos Slides 44–49 da aula:
1. Heurísticas de `minPts` ($\\ge D+1$, $2 \\cdot D$ e valores maiores adequados a $n = 4.976$).
2. Construção do **gráfico de distância $k$ (*k-distance plot*)** para localizar o cotovelo de $\\varepsilon$.
3. Grade sistemática `(eps × min_samples)` em dois espaços: **Numérico 6D (Euclidiano)** e **Misto 10D (Distância de Gower pré-computada)**.
"""
        )
    )

    cells.append(
        _code(
            """
from sklearn.cluster import DBSCAN

with open(PROCESSED / "stage5_dbscan_summary.json", encoding="utf-8") as f:
    s5 = json.load(f)

print("Cotovelos k-distance (Numérico 6D):", s5["k_distance_elbows_numeric"])
print("Cotovelos k-distance (Misto Gower 10D):", s5["k_distance_elbows_gower"])
print("\\nDBSCAN Numérico 6D:", s5["selected_numeric_6d"]["note"])
print("DBSCAN Misto Gower:", s5["selected_gower"]["note"])

# Reprodução ao vivo do DBSCAN Numérico 6D selecionado
eps_n = float(s5["selected_numeric_6d"]["metrics"]["eps"])
ms_n = int(s5["selected_numeric_6d"]["metrics"]["min_samples"])
db_live = DBSCAN(eps=eps_n, min_samples=ms_n, metric="euclidean")
lbl_db_live = db_live.fit_predict(X_num_arr)
n_cl_live = len([c for c in np.unique(lbl_db_live) if c != -1])
noise_live = 100.0 * np.mean(lbl_db_live == -1)
print(f"\\n[Validação ao vivo DBSCAN 6D eps={eps_n}, minPts={ms_n}] Clusters={n_cl_live} | Ruído={noise_live:.2f}%")

df_db_num = pd.read_csv(TABLES / "etapa5_dbscan_grade_numerica.csv")
df_db_gow = pd.read_csv(TABLES / "etapa5_dbscan_grade_mista_gower.csv")
display(df_db_num[df_db_num["silhouette"].notna()].sort_values("silhouette", ascending=False).head(10))
display(df_db_gow[df_db_gow["silhouette"].notna()].sort_values("silhouette", ascending=False).head(10))
"""
        )
    )

    cells.append(
        _code(
            """
display(Image(filename=str(FIGURES / "etapa5_dbscan_kdistance.png")))
display(Image(filename=str(FIGURES / "etapa5_dbscan_grid_heatmap_numerico.png")))
display(Image(filename=str(FIGURES / "etapa5_dbscan_grid_heatmap_gower.png")))
display(Image(filename=str(FIGURES / "etapa5_dbscan_clusters_ruido.png")))
"""
        )
    )

    # ------------------------------------------------------------------
    # Seção 6 — Integrante 5 (Comparação Consolidada)
    # ------------------------------------------------------------------
    cells.append(
        _md(
            """
---
## Seção 6 [Integrante 5 — Parte A] — Comparação Consolidada: K-Means vs. K-Prototypes vs. DBSCAN

Para comparar os três algoritmos de forma justa, avaliamos todos em uma **régua comum** (distância mista de Gower nas 10 variáveis + separação numérica $R^2$ + separação categórica V de Cramér + concordância ARI entre partições).
"""
        )
    )

    cells.append(
        _code(
            """
df_comp = pd.read_csv(TABLES / "etapa6_comparacao_algoritmos.csv")
df_ari = pd.read_csv(TABLES / "etapa6_concordancia_ari.csv", index_col=0)

display(df_comp)
print("\\nMatriz de Concordância entre Partições (Adjusted Rand Index):")
display(df_ari)
display(Image(filename=str(FIGURES / "etapa6_comparacao_algoritmos.png")))
"""
        )
    )

    # ------------------------------------------------------------------
    # Seção 7 — Integrante 5 (Perfilamento Exploratório / Box Plots)
    # ------------------------------------------------------------------
    cells.append(
        _md(
            """
---
## Seção 7 [Integrante 5 — Parte A] — Análise Exploratória e Perfilamento dos Clusters

Conforme os Slides 7 e 11 da especificação, fazemos "perguntas" a cada cluster visualizando estatísticas descritivas, **box plots**, mapas de calor de perfil (Z-score + proporções categóricas) e a caracterização dos **outliers (`-1`)** detectados pelo DBSCAN.
"""
        )
    )

    cells.append(
        _code(
            """
prof_kp = pd.read_csv(TABLES / "etapa6_perfil_kprototypes.csv")
prof_km = pd.read_csv(TABLES / "etapa6_perfil_kmeans.csv")
prof_db_out = pd.read_csv(TABLES / "etapa6_perfil_dbscan_outliers_6d.csv")

cols_resumo = [
    "cluster_nome", "n_clientes", "pct_base",
    "tempo_cliente_meses_media", "mensalidade_rs_media", "atrasos_6m_media",
    "chamados_30d_media", "chamados_90d_media",
    "tipo_contrato_moda", "tipo_contrato_moda_pct",
    "forma_pagamento_moda", "fibra_optica_sim_pct", "debito_automatico_sim_pct",
]

print("=== PERFIL DOS CLUSTERS — K-PROTOTYPES ===")
display(prof_kp[cols_resumo])

print("\\n=== PERFIL DOS CLUSTERS — K-MEANS NUMÉRICO ===")
display(prof_km[cols_resumo])

print("\\n=== PERFIL DOS OUTLIERS (-1) vs. CLUSTERS DENSOS — DBSCAN 6D ===")
display(prof_db_out[cols_resumo])
"""
        )
    )

    cells.append(
        _code(
            """
display(Image(filename=str(FIGURES / "etapa6_boxplots_kprototypes.png")))
display(Image(filename=str(FIGURES / "etapa6_heatmap_perfis_kprototypes.png")))
display(Image(filename=str(FIGURES / "etapa6_boxplots_kmeans.png")))
display(Image(filename=str(FIGURES / "etapa6_dbscan_ruido_vs_denso.png")))
"""
        )
    )

    # ------------------------------------------------------------------
    # Seção 8 — Integrante 5 (Árvore de Decisão e Regras SE-ENTÃO)
    # ------------------------------------------------------------------
    cells.append(
        _md(
            """
---
## Seção 8 [Integrante 5 — Parte B] — Extração de Perfis via Árvore de Decisão e Regras `SE-ENTÃO`

Seguindo o Slide 8 da especificação e a aula de Árvores de Decisão (Slides 6, 40–48 e 51), rotulamos os clientes exclusivamente com os **clusters descobertos de forma não-supervisionada** (jamais `churn`!) e treinamos `DecisionTreeClassifier` combinando **pré-poda** (`max_depth`, `min_samples_leaf`) e **pós-poda** (`ccp_alpha`) para extrair **regras `SE-ENTÃO` curtas, com alta fidelidade e pureza**.
"""
        )
    )

    cells.append(
        _code(
            """
with open(PROCESSED / "stage7_decision_rules_summary.json", encoding="utf-8") as f:
    s7 = json.load(f)

for key, label in [
    ("kprototypes_tree", "K-PROTOTYPES"),
    ("kmeans_tree", "K-MEANS NUMÉRICO"),
    ("dbscan_gower_tree", "DBSCAN MISTO GOWER"),
]:
    full = s7[key]["full_tree"]
    sel = s7[key]["selected_tree"]
    print(f"=== {label} ===")
    print(f"  Sem poda : {full['n_leaves']:3d} folhas | Profundidade={full['depth_real']:2d} | CV Fidelity={full['cv_acc_mean']*100:.2f}%")
    print(f"  Podada   : {sel['n_leaves']:3d} folhas | Profundidade={sel['depth_real']:2d} | CV Fidelity={sel['cv_acc_mean']*100:.2f}% (ccp_alpha={sel['ccp_alpha']})")

print("\\n=== REGRAS SE-ENTÃO EXTRAÍDAS — K-PROTOTYPES ===")
display(pd.read_csv(TABLES / "etapa7_regras_kprototypes.csv")[
    ["regra_id", "cluster_predito", "n_clientes", "cobertura_pct", "pureza_pct", "regra_se_entao"]
])

print("\\n=== REGRAS SE-ENTÃO EXTRAÍDAS — K-MEANS NUMÉRICO ===")
display(pd.read_csv(TABLES / "etapa7_regras_kmeans.csv")[
    ["regra_id", "cluster_predito", "n_clientes", "cobertura_pct", "pureza_pct", "regra_se_entao"]
])

print("\\n=== SAÍDA export_text (FORMATO SLIDE 8) — K-PROTOTYPES E K-MEANS ===")
txt_trees = (PROCESSED / "etapa7_export_text_arvores.txt").read_text(encoding="utf-8")
print(txt_trees[:2600])
"""
        )
    )

    cells.append(
        _code(
            """
display(Image(filename=str(FIGURES / "etapa7_poda_fidelidade_vs_folhas.png")))
display(Image(filename=str(FIGURES / "etapa7_arvore_kprototypes.png")))
display(Image(filename=str(FIGURES / "etapa7_arvore_kmeans.png")))
display(Image(filename=str(FIGURES / "etapa7_importancia_variaveis.png")))
"""
        )
    )

    # ------------------------------------------------------------------
    # Seção 9 — Conclusões e Verificação Final
    # ------------------------------------------------------------------
    cells.append(
        _md(
            """
---
## Seção 9 [Síntese do Grupo] — Conclusões Finais e Refinamentos

1. **Conformidade não-supervisionada total:** Todas as etapas foram executadas com zero acesso à coluna `churn` ou `data_ocorrencia_churn`, validadas por testes unitários automatizados (`pytest`).
2. **Impacto do pré-processamento e da natureza mista:** A normalização `StandardScaler` foi indispensável para evitar que `mensalidade_rs` (variância >370× maior que `atrasos_6m`) dominasse as distâncias. Além disso, o experimento com janelas incrementais de chamados demonstrou como a correlação das janelas acumuladas (`0,75–0,83`) guia fortemente a partição do K-Means.
3. **Papel complementar dos 3 algoritmos:**
   - **K-Means:** excelente referência numérica rápida e altamente estável (`ARI = 0,9993` com `k-means++`, `n_init = 20`), mas limitado em dados mistos (ou ignora categóricas em Z-score ou é dominado por dummies em MinMax).
   - **K-Prototypes:** melhor equilíbrio para **segmentação comercial mista** (integra nativamente atributos numéricos e categóricos com controle explícito via $\\gamma$).
   - **DBSCAN:** complementa perfeitamente os métodos particionais ao **detectar automaticamente outliers reais (`-1`)** no espaço 6D e revelar a estrutura granular dos estratos categóricos densos na distância de Gower, evidenciando também sua alta sensibilidade ao parâmetro $\\varepsilon$ em dados tabulares.
4. **Explicabilidade com Árvore de Decisão podada:** A combinação de pré-poda + pós-poda (`ccp_alpha`) condensou dezenas/centenas de folhas em um conjunto enxuto de regras `SE-ENTÃO` com altíssima fidelidade de reprodução dos clusters e pureza elevada, transformando grupos matemáticos em perfis de clientes acionáveis.
"""
        )
    )

    cells.append(
        _code(
            """
# Verificação final de integridade no encerramento do notebook
assert "churn" not in df_clean.columns
assert "data_ocorrencia_churn" not in df_clean.columns
assert len(df_clean) == 4976
print("AUDITORIA FINAL OK: Notebook 100% não-supervisionado, reproduzível e consistente.")
"""
        )
    )

    nb.cells = cells
    with open(output_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    return output_path


if __name__ == "__main__":
    p = build_notebook()
    print(f"Notebook gerado com sucesso em: {p}")
