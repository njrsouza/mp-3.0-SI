# Mini-Projeto 3 — Clustering Não-Supervisionado (K-Means, K-Prototypes e DBSCAN)

Projeto da disciplina de **Sistemas Inteligentes (CIn | UFPE)** — Prof. Germano C. Vasconcelos.

## Objetivo e Conformidade Não-Supervisionada

Aplicar e comparar **K-Means**, **K-Prototypes** e **DBSCAN** de forma **100% não-supervisionada** sobre a base de clientes de telecomunicações tratada no Miniprojeto 1 (coorte principal, **4.976 clientes**, **10 preditores**, **0 valores ausentes**), **removendo integralmente a coluna `churn`, `data_ocorrencia_churn` e metadados administrativos** (garantido por asserções e testes automatizados `pytest`). Ao final, os clusters descobertos são explicados via análise exploratória (box plots e mapas de calor) e **Árvore de Decisão podada (`DecisionTreeClassifier`)** extraindo regras `SE-ENTÃO`.

---

## Principais Resultados (Régua Comum — Coorte Principal, $n = 4.976$)

| Modelo | Clusters | Ruído (%) | Silhouette (Gower) | Razão Inter/Intra (Gower) | Separação Numérica ($R^2$) | Separação Categórica (V Cramér) |
|---|---:|---:|---:|---:|---:|---:|
| K-Means Numérico ($k=2$) | 2 | 0,0% | 0,1121 | 1,135 | 0,280 | 0,063 |
| K-Means Misto OHE ($k=2$) | 2 | 0,0% | 0,1132 | 1,137 | 0,280 | 0,074 |
| **K-Prototypes ($k=5, \gamma=1,5$)** | **5** | **0,0%** | **0,1141** | **1,448** | **0,431** | **0,432** |
| DBSCAN Misto Gower (`eps=0,06, minPts=50`) | 18 | 36,0% | 0,5365 | 3,572 | 0,202 | 1,000 |
| DBSCAN Numérico 6D (`eps=1,20, minPts=20`) | 3 | 7,0% | 0,0555 | 1,097 | 0,258 | 0,052 |

- **Recomendação prática:** **K-Prototypes ($k=5, \gamma=1,5$)** como motor principal de segmentação comercial (equilíbrio exato 50/50 entre variáveis numéricas e categóricas, 5 personas balanceadas de `15,4%` a `25,5%`), complementado pelo **DBSCAN 6D** como detector automático de outliers críticos (isolando clientes com `3+` chamados/30d ou `4+` atrasos/6m com **100% de pureza** nas regras da Árvore de Decisão).

---

## Estrutura do Repositório

```text
clustering_churn/
├── apresentacao/                   # Materiais completos e slides HTML + React -> PDF
│   ├── GUIA_APRESENTACAO.md        # Guia completo do projeto + roteiro sequencial (26 slides)
│   ├── checklist_requisitos_professor.md
│   ├── graficos/                   # 22 gráficos PNG em alta resolução numerados (01_ a 22_)
│   ├── tabelas/                    # 18 tabelas CSV numeradas (01_ a 18_)
│   ├── resumo_por_integrante/      # Roteiros individuais: integrante_1.md .. integrante_5.md
│   └── slides_react/               # Pasta isolada da apresentação em HTML + React e conversão PDF
│       ├── geracao_slides/         # Fluxo de geração dos slides (HTML + React + Vite)
│       └── conversao_pdf/          # Fluxo isolado de conversão para PDF 1920x1080 (Playwright)
├── notebooks/
│   └── miniprojeto3_clustering_churn.ipynb  # Notebook consolidado, executado e auditado
├── data/
│   ├── input/                      # Cópia imutável de churn_imputed.csv (saída do MP1)
│   └── processed/                  # Base limpa sem churn, rótulos dos clusters e resumos JSON
├── src/
│   ├── data_prep.py                # Etapa 1: limpeza anti-vazamento, escalas e visões
│   ├── metrics.py                  # Etapa 2: 5 métricas (Elbow, Sil, CH, DB, BIC) + Intra/Inter
│   ├── kmeans_exp.py               # Etapa 3: K-Means, votação, inicialização e representações
│   ├── kprototypes_exp.py          # Etapa 4: K-Prototypes, estudo de gamma e Cao vs Huang
│   ├── dbscan_exp.py               # Etapa 5: DBSCAN, k-distance plot e grades 6D / Gower 10D
│   ├── comparison_eda.py           # Etapa 6: comparação comum, box plots e mapas de perfil
│   ├── decision_rules.py           # Etapa 7: Árvore de Decisão (pré+pós-poda) e regras SE-ENTÃO
│   ├── build_notebook.py           # Etapa 8: gerador programático do notebook final
│   └── build_presentation_kit.py   # Etapa 8: sincronização dos insumos em apresentacao/
├── tests/                          # Bateria completa de testes automatizados (pytest)
├── docs/
│   ├── diario_decisoes.md          # Diário cronológico de todas as decisões e justificativas
│   └── guia_estudo_equipe.md       # Guia didático consolidado dos 5 integrantes
├── reports/
│   ├── figures/
│   └── tables/
├── requirements.txt
└── README.md
```

---

## Como Reproduzir Todo o Projeto

```powershell
# 1. Criar ambiente virtual (se ainda não existir) e instalar dependências
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

# 2. Executar as etapas do pipeline (em ordem)
.venv\Scripts\python -m src.data_prep
.venv\Scripts\python -m src.metrics
.venv\Scripts\python -m src.kmeans_exp
.venv\Scripts\python -m src.kprototypes_exp
.venv\Scripts\python -m src.dbscan_exp
.venv\Scripts\python -m src.comparison_eda
.venv\Scripts\python -m src.decision_rules

# 3. Sincronizar a pasta apresentacao/ e regenerar + executar o Jupyter Notebook
.venv\Scripts\python -m src.build_presentation_kit
.venv\Scripts\python -m src.build_notebook
.venv\Scripts\python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=600 --inplace notebooks\miniprojeto3_clustering_churn.ipynb

# 4. Rodar todos os testes automatizados (incluindo garantia anti-vazamento)
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
.venv\Scripts\python -m pytest -v
```

---

## Divisão da Equipe (5 Integrantes)

Consulte [apresentacao/GUIA_APRESENTACAO.md](apresentacao/GUIA_APRESENTACAO.md) e os guias individuais em `apresentacao/resumo_por_integrante/`:

- **Integrante 1 (Slides 1–6):** Problema não-supervisionado, base do MP1, normalização, visões e as 5 métricas + Intra/Inter-cluster.
- **Integrante 2 (Slides 7–11):** K-Means (votação das 5 métricas, sensibilidade à inicialização e dilema com categóricas).
- **Integrante 3 (Slides 12–16):** K-Prototypes (dados mistos nativos, calibração de $\gamma$ e `Cao` vs `Huang`).
- **Integrante 4 (Slides 17–20):** DBSCAN (`minPts`, gráfico *k-distance*, grades 6D / Gower e detecção de ruído).
- **Integrante 5 (Slides 21–26):** Comparação final, perfilamento exploratório (box plots + 5 personas), Árvore de Decisão podada + regras `SE-ENTÃO` e conclusões.
