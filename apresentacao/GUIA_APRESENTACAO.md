# Guia Completo do Projeto e Roteiro da Apresentação — Mini-Projeto 3 (Clustering)

> **Como usar este documento:**  
> Este arquivo foi escrito para cumprir **dois papéis ao mesmo tempo**:
> 1. **Compreensão completa do projeto do zero:** qualquer pessoa que ler este documento do início ao fim entenderá *por que fizemos cada escolha, como funcionam os algoritmos, o que os números reais da base mostram e quais perfis de clientes foram descobertos* — sem precisar ter conhecimento prévio.
> 2. **Roteiro lógico e sequencial para construir os slides finais:** traz a estrutura sugerida de **26 slides** (já dividida de forma equilibrada entre **Integrante 1, Integrante 2, Integrante 3, Integrante 4 e Integrante 5**), indicando exatamente **título, conteúdo, números reais, gráficos (`graficos/`), tabelas (`tabelas/`) e o que falar na hora**.
>
> **Nota importante:** Conforme solicitado, esta pasta `apresentacao/` reúne **todos os insumos** (documentação, 22 gráficos em alta resolução e 18 tabelas CSV), **sem gerar arquivo `.pptx` ou `.pdf` final**, deixando a equipe livre para montar os slides no PowerPoint, Google Slides, Canva ou Figma.

---

## Parte 0 — Visão Geral do Projeto (Leia Primeiro!)

### O que é este projeto?
No **Miniprojeto 1**, nosso grupo limpou e imputou uma base real/didática de clientes de telecomunicações (`churn_imputed.csv`). No **Miniprojeto 2**, usamos aprendizagem **supervisionada** (Árvores de Decisão e XGBoost) para prever quem cancelaria o serviço (`churn`).

Agora, no **Miniprojeto 3**, mudamos completamente de paradigma: resolvemos um problema **100% NÃO-SUPERVISIONADO** (*clustering* / agrupamento).
- **Regra eliminatória do professor (nota zero se violada):** **Removemos integralmente a coluna `churn`** (e também `data_ocorrencia_churn` e mais 21 metadados/IDs). O algoritmo **nunca vê quem cancelou ou permaneceu**.
- **Objetivo:** Olhar apenas para as **10 características comportamentais e cadastrais** dos **4.976 clientes da coorte principal** e descobrir **grupos naturais** (*clusters*) de clientes parecidos entre si — comparando **3 algoritmos de famílias distintas**:
  1. **K-Means** (particional por centróides — distância Euclidiana);
  2. **K-Prototypes** (particional para **dados mistos** — combina distância Euclidiana nas numéricas + *Simple Matching* nas categóricas com peso $\gamma$);
  3. **DBSCAN** (baseado em **densidade** — não exige escolher $k$ antes e detecta **ruído / outliers `-1`** automaticamente).
- **Fechamento interpretável (Slide 8 da especificação):** Depois de encontrar os clusters sem usar `churn`, usamos uma **Árvore de Decisão podada (`DecisionTreeClassifier`)** tendo os **próprios clusters descobertos como alvo** (jamais `churn`!) para extrair **regras `SE-ENTÃO`** curtas e legíveis que descrevem o perfil de cada segmento.

### Mapa de Divisão para os 5 Integrantes

| Integrante | Slides Sugeridos | Tempo Sugerido | Bloco sob Responsabilidade | Arquivo Individual de Estudo |
|---|---:|---:|---|---|
| **Integrante 1** | Slides 1 a 6 (6 slides) | ~3–4 min | Contexto não-supervisionado, base do MP1, normalização, visões de dados, as 5 métricas de escolha de $k$ e distâncias Intra/Inter-cluster | [integrante_1.md](resumo_por_integrante/integrante_1.md) |
| **Integrante 2** | Slides 7 a 11 (5 slides) | ~3–4 min | **K-Means:** escolha de $k$ pelas 5 métricas, sensibilidade à inicialização (`random` vs `k-means++`), efeito das representações (numérica vs OHE vs incremental) e clusters obtidos | [integrante_2.md](resumo_por_integrante/integrante_2.md) |
| **Integrante 3** | Slides 12 a 16 (5 slides) | ~3–4 min | **K-Prototypes:** dados mistos nativos, escolha de $k$, estudo paramétrico de $\gamma$ (cruzamento perfeito numérico vs categórico em $\gamma=1,5$), `Cao` vs `Huang` e clusters obtidos | [integrante_3.md](resumo_por_integrante/integrante_3.md) |
| **Integrante 4** | Slides 17 a 20 (4 slides) | ~3–4 min | **DBSCAN:** paradigma de densidade, heurísticas de `minPts`, gráfico *k-distance*, grade `(eps × min_samples)` em 6D Numérico vs 10D Gower e detecção de ruído (`-1`) | [integrante_4.md](resumo_por_integrante/integrante_4.md) |
| **Integrante 5** | Slides 21 a 26 (6 slides) | ~4–5 min | **Comparação consolidada** na régua comum Gower, **perfilamento exploratório** (box plots, heatmap e 5 personas), **Árvore de Decisão podada + regras `SE-ENTÃO`** e **conclusões finais** | [integrante_5.md](resumo_por_integrante/integrante_5.md) |

> **Fluxo da narrativa da equipe:**  
> **Integrante 1** prepara os dados e explica a "régua" de avaliação → **Integrante 2** mostra o K-Means (e sua limitação com categóricas) → **Integrante 3** resolve dados mistos com K-Prototypes → **Integrante 4** traz o olhar de densidade e outliers com DBSCAN → **Integrante 5** compara os três de forma justa, revela quem está em cada cluster e traduz tudo em regras `SE-ENTÃO` com Árvore de Decisão.

---

## Parte 1 — Roteiro Sequencial Slide por Slide (26 Slides)

---

### BLOCO DO INTEGRANTE 1 — Base, Pré-processamento e Métricas de Avaliação (Slides 1 a 6)

#### Slide 1 — Capa e Agenda da Apresentação *(Integrante 1)*
- **Objetivo:** Apresentar título, disciplina, integrantes e mapa da apresentação.
- **Conteúdo sugerido:**
  - Título: *Mini-Projeto 3 — Descoberta de Perfis de Clientes com Clustering Não-Supervisionado*
  - Subtítulo: *Comparação entre K-Means, K-Prototypes e DBSCAN + Extração de Regras via Árvore de Decisão*
  - Disciplina: Sistemas Inteligentes — CIn | UFPE (Prof. Germano Vasconcelos)
  - Agenda em 5 blocos (correspondendo aos 5 integrantes).
- **O que falar:** Abrir contextualizando que no MP3 deixamos de prever churn (supervisionado) para descobrir padrões e grupos naturais na base de clientes (não-supervisionado), comparando 3 paradigmas diferentes de clustering.

#### Slide 2 — Definição do Problema, Base do MP1 e Garantia Anti-Vazamento *(Integrante 1)*
- **Objetivo:** Deixar claro para o professor, logo no início, que a regra eliminatória (sem `churn`) foi seguida com rigor absoluto.
- **Conteúdo sugerido:**
  - Origem dos dados: saída limpa e imputada do MP1 (`churn_imputed.csv` — 4.990 elegíveis, **0 nulos nos 10 preditores**).
  - Filtro de coorte: **Coorte Principal = 4.976 clientes** (excluídos os 14 novos com < 60 dias de casa por não terem exposição completa em `chamados_60d`/`90d`, mantendo continuidade com MP1/MP2).
  - **23 colunas removidas e bloqueadas por testes automatizados (`pytest`):**
    - Alvo e vazamento (2): **`churn`** e **`data_ocorrencia_churn`**.
    - IDs (2): `id_cliente`, `source_rows`.
    - Constantes na coorte (4): `data_corte`, `coorte`, `exposicao_completa_30d/60d`.
    - Redundância perfeita (2): `tempo_cliente_dias` (corr = `1,000` com meses) e `data_aquisicao_cliente`.
    - Metadados de auditoria do MP1 (13): `partition`, `status_suporte`, `exposicao_completa_90d` e as 10 flags `imputed_*`.
  - **10 preditores mantidos:** 6 numéricos (`tempo_cliente_meses`, `mensalidade_rs`, `atrasos_6m`, `chamados_30d/60d/90d`), 2 categóricos (`tipo_contrato`, `forma_pagamento`) e 2 binários (`fibra_optica`, `debito_automatico`).
- **Tabela de apoio:** `tabelas/02_distribuicao_categoricas_etapa1.csv`
- **O que falar:** Explicar que em clustering não há gabarito; remover `churn` e `data_ocorrencia_churn` (e travar isso com testes unitários) garante 100% de aderência à regra do projeto. Também justificar por que flags `imputed_*` e `partition` não entram (para não agrupar clientes por falhas cadastrais ou sorteios do MP1).

#### Slide 3 — Por que Normalizar? Escalas Originais vs. `StandardScaler` *(Integrante 1)*
- **Objetivo:** Demonstrar visual e numericamente por que a normalização é "ponto-chave" (Slide 8 da especificação).
- **Gráfico principal:** `graficos/01_etapa1_escalas_antes_depois.png`
- **Tabela de apoio:** `tabelas/01_estatisticas_numericas_etapa1.csv`
- **Números exatos para destacar:**
  - `mensalidade_rs`: R\$ 49,90 a R\$ 136,42 (média R\$ 83,41; **DP = 18,31**).
  - `tempo_cliente_meses`: 2 a 72 meses (média 24,78; **DP = 15,50**).
  - `atrasos_6m`: 0 a 5 (média 1,05; **DP = 0,95**) | `chamados_30d`: 0 a 7 (**DP = 0,80**).
  - **Impacto:** A variância de `mensalidade_rs` ($335,3$) é **> 370× maior** que a de `atrasos_6m` ($0,90$) e **> 520× maior** que a de `chamados_30d` ($0,64$).
  - Com **`StandardScaler` (Z-score)**, todas as 6 variáveis passam a ter **média = 0 e desvio-padrão = 1**.
- **O que falar:** Usar o exemplo intuitivo: sem padronizar, R\$ 10 de diferença na fatura pesam mais na distância Euclidiana do que 5 atrasos de pagamento! O Z-score coloca todas as variáveis na mesma régua.

#### Slide 4 — Achado de Pré-processamento: Multicolinearidade nos Chamados e Visões de Dados *(Integrante 1)*
- **Objetivo:** Mostrar um insight técnico de alto nível que vai explicar resultados dos próximos slides.
- **Gráfico principal:** `graficos/02_etapa1_correlacao_chamados.png`
- **Conteúdo sugerido:**
  - As janelas `chamados_30d <= chamados_60d <= chamados_90d` são **acumuladas** → correlações de **`0,75`** (30d–60d) e **`0,83`** (60d–90d). Um chamado dos últimos 30 dias conta **3 vezes** na distância Euclidiana!
  - Criamos também uma visão alternativa com **incrementos disjuntos** (`0–30d`, `31–60d`, `61–90d`), onde a correlação despenca para **`0,05–0,06`** — para testar nos algoritmos o impacto dessa redundância.
  - **3 visões preparadas para respeitar cada algoritmo:**
    1. *Numérica padronizada* (6 cols) → K-Means e DBSCAN numéricos.
    2. *Mista codificada One-Hot* (14 cols, Z-score e MinMax) → teste comparativo no K-Means.
    3. *Mista nativa* (6 numéricas Z-score + 4 categóricas/binárias nativas) → K-Prototypes (e matriz de **Gower** para DBSCAN misto e comparação justa).
- **O que falar:** Explicar que em vez de "forçar" uma única matriz para todos os algoritmos, preparamos visões adequadas à matemática de cada método — e ainda testaremos a hipótese da contagem tripla de chamados.

#### Slide 5 — Como Avaliar sem Gabarito? Relação Within-Between e as 5 Métricas *(Integrante 1)*
- **Objetivo:** Apresentar a metodologia de avaliação exigida pelo Slide 7 da especificação e Slides 20–23 da aula.
- **Conteúdo sugerido:**
  - **Princípio geométrico (*Within* vs. *Between*, Slides 20–21):** queremos **baixa distância Intra-cluster** (grupos compactos) e **alta distância Inter-cluster** (grupos bem separados) → alta **razão Inter/Intra**.
  - **As 5 métricas para escolher $k$ (critério da maioria — ref. *Are You Still Using the Elbow Method?*):**
    1. **Elbow (SSE / Custo):** detecção geométrica do joelho/cotovelo (*Kneedle*).
    2. **Silhouette ($-1$ a $+1$):** **MAIOR** é melhor (suporta Euclidiana e distância mista Gower).
    3. **Calinski-Harabasz:** razão *Between/Within* — **MAIOR** é melhor.
    4. **Davies-Bouldin:** sobreposição média entre clusters vizinhos — **MENOR** é melhor.
    5. **BIC ($\ln L - \frac{p}{2}\ln n$, convenção Mazzanti):** ajuste penalizado por complexidade — **MAIOR** é melhor.
  - **Regra de decisão:** vence o $k$ com maior número de votos; em caso de empate, desempate transparente pela maior Silhouette.
- **O que falar:** Destacar a frase do professor no Slide 7: em aprendizado não-supervisionado não existe uma única métrica conclusiva — por isso combinamos 5 critérios independentes e validamos também com distâncias Intra e Inter-cluster.

#### Slide 6 — Validação Controlada do Módulo de Métricas ($k_{\text{real}} = 4$) *(Integrante 1)*
- **Objetivo:** Provar visualmente que nossas 5 métricas funcionam perfeitamente antes de rodar nos dados reais (e ensinar à plateia como ler as 5 curvas).
- **Gráfico principal:** `graficos/03_etapa2_validacao_metricas_sintetico.png`
- **Tabela de apoio:** `tabelas/03_validacao_sintetica_5metricas.csv`
- **Números exatos:** Em um conjunto sintético controlado com 4 grupos reais, **todas as 5/5 métricas acertaram $k = 4$** (`Silhouette = 0,7705`, `CH = 5.629,7`, `DB = 0,3241`, `BIC = -2.151,8`, `Razão Inter/Intra = 6,73`).
- **Frase de transição para o Integrante 2:** *"Com a base limpa sem `churn`, padronizada e nossas 5 réguas de avaliação validadas, passo para o Integrante 2 apresentar o primeiro algoritmo sobre os 4.976 clientes reais: o K-Means."*

---

### BLOCO DO INTEGRANTE 2 — Algoritmo 1: K-Means (Slides 7 a 11)

#### Slide 7 — K-Means: Fundamento e Escolha de $k$ pelas 5 Métricas *(Integrante 2)*
- **Objetivo:** Explicar rapidamente o K-Means (centróides + distância Euclidiana) e mostrar o resultado real das 5 métricas em $k = 2 \dots 10$.
- **Gráfico principal:** `graficos/04_etapa3_kmeans_5metricas.png`
- **Tabela de apoio:** `tabelas/04_kmeans_metricas_numericas.csv`
- **Números exatos (`numeric_scaled`, 6 numéricas Z-score):**
  - **Silhouette:** vota em **$k = 2$** (`0,2807`, caindo bruscamente para `0,1905` em $k=3$).
  - **Calinski-Harabasz:** vota em **$k = 2$** (`1.933,7`).
  - **Elbow** e **Davies-Bouldin:** votam em **$k = 5$** (`SSE = 14.994`, `DB = 1,389`).
  - **BIC:** cresce continuamente até $k = 10$ (comportamento típico em distribuições contínuas não-esféricas).
  - **Resultado da votação:** Empate 2×2 entre $k=2$ e $k=5$ → desempate transparente pela maior Silhouette → **$k = 2$**.
- **O que falar:** Mostrar como os dados reais diferem do exemplo sintético: as métricas não dão 5/5 unânime, e a combinação das 5 curvas deixa claro por que $k=2$ oferece a separação mais forte (pico nítido de Silhouette e CH).

#### Slide 8 — Variação Paramétrica 1: Efeito da Inicialização (`random` vs `k-means++`) *(Integrante 2)*
- **Objetivo:** Comprovar empiricamente os Slides 16–18 da aula sobre impacto da inicialização aleatória.
- **Gráfico principal:** `graficos/05_etapa3_kmeans_variacao_parametrica.png` *(Painel direito)*
- **Tabela de apoio:** `tabelas/05_kmeans_sensibilidade_inicializacao.csv`
- **Números exatos (15 sementes independentes em $k = 2$):**
  | Configuração | Inércia Mín | Inércia Máx | DP Inércia | Iterações Médias | Estabilidade ARI Médio |
  |---|---:|---:|---:|---:|---:|
  | `random` (`n_init=1`) | 21.498,3 | 21.498,6 | 0,11 | 11,73 | 0,9951 |
  | `k-means++` (`n_init=1`) | 21.498,3 | **26.327,0** | **1.204,4** | 9,67 | **0,8609** (mín `-0,0002`) |
  | `k-means++` (`n_init=10`) | 21.498,3 | 21.498,4 | 0,03 | 7,00 | 0,9980 |
  | **`k-means++` (`n_init=20`)** | **21.498,3** | **21.498,3** | **0,01** | **6,67** | **0,9993** |
- **O que falar:** Com `n_init = 1`, mesmo o `k-means++` caiu em um mínimo local ruim (inércia +22% pior!). Rodar múltiplas reinicializações (`n_init = 20`) eliminou totalmente a instabilidade (`ARI = 0,9993`) e reduziu as iterações quase pela metade — validando na prática o Slide 18 da aula.

#### Slide 9 — Variação Paramétrica 2: Efeito das Representações (Numéricas vs. One-Hot vs. Incremental) *(Integrante 2)*
- **Objetivo:** Mostrar o dilema do K-Means com variáveis categóricas e o efeito da redundância nos chamados.
- **Gráfico principal:** `graficos/05_etapa3_kmeans_variacao_parametrica.png` *(Painéis esquerdo e central)*
- **Achados concretos:**
  1. **Mista One-Hot + Z-score (14 cols):** elege o mesmo $k=2$, Silhouette cai para `0,2166` e a concordância com o K-Means puramente numérico é **`ARI = 0,9330`**! Ou seja, em Z-score as dummies `{0,1}` (variância $\le 0,25$) são **quase ignoradas** frente às numéricas (variância `1,0`).
  2. **Mista One-Hot + MinMax `[0,1]` (14 cols):** extremo oposto — numéricas comprimidas em `[0,1]` perdem variância (~`0,04`), e as dummies passam a dominar, empurrando 3/5 métricas para $k = 10$.
  3. **Chamados Incrementais (sem contagem tripla):** ao remover a correlação `0,75–0,83` dos chamados acumulados, a Silhouette máxima cai de `0,281` ($k=2$) para `0,176` ($k=7$, `ARI = 0,105`), provando que a partição $k=2$ do K-Means padrão é fortemente guiada pela intensidade de suporte.
- **O que falar:** Explicar claramente o dilema: no K-Means não existe um "peso limpo" entre números e categorias — ou as categorias somem (Z-score) ou esmagam os números (MinMax).

#### Slide 10 — Resultado do K-Means Selecionado ($k = 2$): Projeção PCA e Distâncias Intra/Inter *(Integrante 2)*
- **Objetivo:** Apresentar os grupos formados e sua qualidade estrutural (*Within* vs. *Between*).
- **Gráfico principal:** `graficos/06_etapa3_kmeans_pca_clusters.png`
- **Números exatos:**
  - **Cluster 1:** 1.501 clientes (**30,2%**) — `intra_centroid = 2,147` (perfil com alta demanda de suporte: média `3,30` chamados/90d).
  - **Cluster 2:** 3.475 clientes (**69,8%**) — `intra_centroid = 1,901` (perfil tranquilo: média `1,03` chamados/90d).
  - **Distâncias globais (Euclidiana 6D):** Intra centróide = `1,975` | Inter centróides = `2,824` | **Razão Inter/Intra par-a-par = `1,446`**.
  - **Avaliação na métrica mista comum (Gower 10D):** Silhouette Gower = `0,1121` | Razão Inter/Intra Gower = `1,135` | Separação categórica (V de Cramér médio) = apenas **`0,063`**.
- **O que falar:** Mostrar na projeção PCA (onde PC1 explica 42,9% da variância) que o corte é super nítido ao longo de PC1 (suporte), mas quase cego para contrato, pagamento, fibra e débito.

#### Slide 11 — Balanço do K-Means e Transição para K-Prototypes *(Integrante 2)*
- **Objetivo:** Sintetizar forças e limitações do K-Means e passar o bastão ao Integrante 3.
- **Conteúdo sugerido:**
  - **Pontos fortes:** rápido, escalável, estabilidade quase perfeita (`ARI = 0,9993` com `k-means++`, `n_init=20`), fronteira clara no eixo de suporte.
  - **Limitações observadas na nossa base:** ignora variáveis categóricas/binárias importantes (`V de Cramér = 0,063`), gera apenas 2 macro-grupos e sofre com o dilema Z-score vs. MinMax ao tentar incluir One-Hot.
- **Frase de transição para o Integrante 3:** *"Como nossa base é mista — com contrato, pagamento, fibra óptica e débito automático —, o Integrante 3 vai mostrar como o K-Prototypes resolve exatamente essa limitação combinando números e categorias nativamente."*

---

### BLOCO DO INTEGRANTE 3 — Algoritmo 2: K-Prototypes (Slides 12 a 16)

#### Slide 12 — K-Prototypes: Unindo K-Means (Numéricas) e K-Modes (Categóricas) *(Integrante 3)*
- **Objetivo:** Explicar a formulação teórica do algoritmo (Slides 30–37 da aula) aplicada aos nossos 10 atributos.
- **Conteúdo sugerido:**
  - Fórmula mista: $d(x, y) = d_1(x_{\text{num}}, y_{\text{num}}) + \gamma \, d_2(x_{\text{cat}}, y_{\text{cat}})$
    - Parte numérica ($d_1$): distância Euclidiana quadrática sobre as 6 variáveis padronizadas (centróide = média).
    - Parte categórica ($d_2$): *Simple Matching* (K-Modes) sobre as 4 variáveis categóricas/binárias nativas (`tipo_contrato`, `forma_pagamento`, `fibra_optica`, `debito_automatico` — centróide = **moda**).
    - Parâmetro **`gamma` ($\gamma$)**: controla o peso relativo entre categorias e números (Slide 35: heurística = média dos desvios-padrão numéricos = `1,0`; padrão `kmodes` = `0,5 * DP = 0,5`).
- **O que falar:** Explicar de forma simples que tratar `fibra_optica` e `debito_automatico` como categorias `"Sim"`/`"Não"` evita centróides artificiais como "0,63 de fibra óptica" e permite controlar explicitamente o equilíbrio entre comportamento numérico e perfil cadastral.

#### Slide 13 — Escolha de $k$ no K-Prototypes pelas 5 Métricas *(Integrante 3)*
- **Objetivo:** Mostrar o painel das 5 métricas sobre os dados mistos nativos e a vitória direta de $k = 5$.
- **Gráfico principal:** `graficos/07_etapa4_kprototypes_5metricas.png`
- **Tabela de apoio:** `tabelas/06_kprototypes_metricas_padrao.csv`
- **Números exatos (`kprototypes_native`, $k = 2 \dots 10$):**
  - **Elbow (custo misto):** vota em **$k = 5$** (`custo = 19.017,3`).
  - **Davies-Bouldin:** vota em **$k = 5$** (`1,711`).
  - **Silhouette (Distância mista Gower):** vota em $k = 3$ (`0,1777`).
  - **Calinski-Harabasz:** vota em $k = 2$ (`1.387,0`).
  - **BIC:** vota em $k = 10$.
  - **Resultado da votação:** **Maioria direta (sem empate) em $k = 5$** (2/5 votos)!
- **O que falar:** Enfatizar a transparência metodológica: avaliamos o Elbow no custo nativo do K-Prototypes, a Silhouette na distância mista de Gower (justa para dados mistos) e CH/DB/BIC na base mista padronizada. Ao incluir as variáveis categóricas, a estrutura real da base se revela em **5 grupos** (e não apenas 2 como no K-Means!).

#### Slide 14 — Estudo Paramétrico de $\gamma$ (`gamma`): O Cruzamento Perfeito *(Integrante 3)*
- **Objetivo:** Apresentar o resultado mais marcante da Etapa 4 — a calibração científica de $\gamma$ (Slides 35–36 e Huang, 1997).
- **Gráfico principal:** `graficos/08_etapa4_kprototypes_variacao_gamma.png` *(Painéis esquerdo e central)*
- **Tabela de apoio:** `tabelas/07_kprototypes_variacao_gamma.csv`
- **Números exatos ($k = 5$):**
  | `gamma` ($\gamma$) | Separação Numérica ($R^2$) | Separação Categórica (V de Cramér) | Silhouette Gower | Razão Inter/Intra Gower |
  |---:|---:|---:|---:|---:|
  | 0,10 | 0,499 | 0,232 | 0,0738 | 1,290 |
  | 0,50 *(padrão `kmodes`)* | 0,497 | 0,248 | 0,0872 | 1,316 |
  | 1,00 *(heurística Slide 35)* | 0,457 | 0,365 | 0,0909 | 1,386 |
  | **1,50 *(escolhido — equilíbrio)*** | **0,431** | **0,432** | **0,1141** | **1,448** |
  | 2,00 | 0,408 | 0,476 | 0,1334 | 1,488 |
  | 3,00 | 0,351 | 0,556 | 0,2040 | 1,600 |
- **O que falar:** Apontar para o cruzamento exato das curvas vermelha e azul em **`gamma = 1,50`**! Abaixo de `0,75`, o algoritmo subaproveita as categorias; acima de `2,0`, sacrifica demais as variáveis numéricas. Em `1,50`, atingimos equilíbrio quase perfeito (`43,1%` numérico vs. `43,2%` categórico) e elevamos a Silhouette Gower em +31% sobre o padrão da biblioteca!

#### Slide 15 — Sensibilidade à Inicialização (`Cao` vs. `Huang`) e Distâncias Intra/Inter *(Integrante 3)*
- **Objetivo:** Mostrar o efeito da inicialização no K-Prototypes e as métricas de compactação/separação do modelo final.
- **Gráfico principal:** `graficos/08_etapa4_kprototypes_variacao_gamma.png` *(Painel direito)*
- **Tabela de apoio:** `tabelas/08_kprototypes_inicializacao_cao_huang.csv`
- **Números exatos:**
  - Com `n_init = 1` em 5 sementes: `Huang` (`gamma=0,5`) obteve `ARI = 0,722` (custo `19.162`) vs. `Cao` com `ARI = 0,545` (custo `19.259`); em `gamma = 1,0`, ambos ficam em `ARI ≈ 0,55–0,56`. Isso reforça a importância de usar múltiplas inicializações (`n_init >= 5`) para escapar de mínimos locais.
  - **Qualidade do modelo selecionado ($k = 5, \gamma = 1,50$):**
    - Distância Intra Gower = **`0,2437`** | Inter Gower = **`0,3529`** | **Razão Inter/Intra Gower = `1,448`** (vs. `1,135` do K-Means!).
    - Distância Intra K-Prototypes = `2,909` | Inter K-Prototypes = `3,962` | Razão = `1,362`.
    - Associação por variável categórica (V de Cramér): **`fibra_optica = 0,909`**, **`debito_automatico = 0,348`**, **`tipo_contrato = 0,261`**, **`forma_pagamento = 0,212`**.
- **O que falar:** Destacar que, diferente do K-Means, o K-Prototypes reduziu drasticamente a distância intra-cluster mista (`0,312 → 0,244`), criando grupos muito mais homogêneos quando olhamos o cliente completo.

#### Slide 16 — Visão dos 5 Clusters do K-Prototypes (PCA + Composição Categórica) *(Integrante 3)*
- **Objetivo:** Mostrar visualmente os 5 grupos balanceados e a separação clara de Fibra Óptica, Contrato e Débito Automático.
- **Gráfico principal:** `graficos/09_etapa4_kprototypes_pca_clusters.png`
- **Destaques visuais:**
  - Tamanhos altamente equilibrados: **C1 = 23,9%**, **C2 = 19,1%**, **C3 = 25,5%**, **C4 = 15,4%**, **C5 = 16,0%**.
  - **C1, C2 e C5** concentram 90%–98% de clientes com **Fibra Óptica** (mas se diferenciam por contrato Mensal vs. Longo/Débito vs. Crise de Suporte).
  - **C3 e C4** concentram 95%–98% de clientes **sem Fibra** (diferenciados por baixo vs. alto atrito de suporte).
- **Frase de transição para o Integrante 4:** *"Até aqui, K-Means e K-Prototypes forçaram todos os 4.976 clientes a entrar em algum cluster — inclusive casos extremos. Agora o Integrante 4 apresenta o terceiro paradigma, o DBSCAN, que agrupa por densidade e isola automaticamente os outliers."*

---

### BLOCO DO INTEGRANTE 4 — Algoritmo 3: DBSCAN (Slides 17 a 20)

#### Slide 17 — DBSCAN: Paradigma de Densidade, `minPts` e Gráfico *k-distance* *(Integrante 4)*
- **Objetivo:** Explicar *core/border/noise points* (Slides 38–43) e mostrar como calibramos `minPts` e `eps` cientificamente (Slides 44–49).
- **Gráfico principal:** `graficos/10_etapa5_dbscan_kdistance.png`
- **Conteúdo sugerido:**
  - Sem escolher $k$ a priori: o DBSCAN depende apenas do raio **`eps` ($\varepsilon$)** e da densidade mínima **`minPts` (`min_samples`)**, classificando pontos isolados como **ruído (`-1`)**.
  - **Heurísticas de `minPts` (Slides 44–47):**
    - Espaço Numérico 6D: $D+1 = 7$, $2 \cdot D = 12$ e valores maiores (`20, 30, 50`) para $n = 4.976$.
    - Espaço Misto 10D (Gower): $D+1 = 11$, $2 \cdot D = 20$ e valores maiores (`30, 50, 80`).
  - **Cotovelos identificados automaticamente nos gráficos *k-distance*:**
    - 6D Numérico: `eps ≈ 1,22` (`minPts=7`) a `1,79` (`minPts=50`).
    - 10D Gower: `eps ≈ 0,072` (`minPts=11`) a `0,146` (`minPts=80`).
- **O que falar:** Ressaltar que não escolhemos `eps` no chute — usamos exatamente o gráfico *k-distance* da aula para encontrar a "dobra" onde os clientes saem das regiões densas para as regiões esparsas (potencial ruído).

#### Slide 18 — Variação Paramétrica no DBSCAN Numérico 6D: Transição de Fase e Outliers *(Integrante 4)*
- **Objetivo:** Mostrar o mapa de sensibilidade `(eps × min_samples)` no espaço numérico 6D e a configuração selecionada.
- **Gráfico principal:** `graficos/11_etapa5_dbscan_grid_heatmap_numerico.png`
- **Tabela de apoio:** `tabelas/09_dbscan_grade_numerica.csv`
- **Números exatos:**
  - `eps <= 0,90`: fragmentação alta (6 a 57 micro-clusters) e muito ruído (11% a 89%).
  - **Melhor configuração não-degenerada (`eps = 1,20, min_samples = 20`):** encontra **3 clusters naturais** (`56,0%`, `29,0%` e `8,0%`) + **348 clientes de ruído (`7,0%`)**, com `Silhouette = 0,146`, `CH = 804,5`, `Intra = 2,576`, `Inter = 3,329` (`Razão = 1,292`).
  - **`eps >= 1,35`:** transição abrupta — toda a nuvem se funde em **1 único cluster gigante** (93%–99% dos clientes), deixando apenas os outliers extremos como `-1`!
- **O que falar:** Mostrar a linha vertical invisível entre `eps = 1,20` e `eps = 1,35` no heatmap — exatamente na região prevista pelo *k-distance plot*! Isso ilustra na prática quão sensível o DBSCAN é à escolha de $\varepsilon$ em dados tabulares 6D.

#### Slide 19 — Variação Paramétrica no DBSCAN Misto 10D (Gower): O Salto Discreto de `0,10` *(Integrante 4)*
- **Objetivo:** Apresentar um achado matemático brilhante sobre DBSCAN com distância mista de Gower.
- **Gráfico principal:** `graficos/12_etapa5_dbscan_grid_heatmap_gower.png`
- **Tabela de apoio:** `tabelas/10_dbscan_grade_mista_gower.csv`
- **Explicação cristalina:**
  - Como a base tem 10 variáveis na distância de Gower, diferir em **1 única coluna categórica** soma exatos **`0,10`** ($1/10$) à distância.
  - Por isso, para **`eps <= 0,10`**, dois clientes só se conectam se tiverem **exatamente as mesmas 4 categorias** ($3 \times 3 \times 2 \times 2 = 36$ combinações possíveis!):
    - Com `minPts = 11..30` e `eps = 0,08–0,10`: recupera **35–36 clusters** (todos os estratos categóricos).
    - Com **`eps = 0,06, minPts = 50`**: isola os **18 estratos categóricos mais densos** com altíssima nitidez (**`Silhouette Gower = 0,5365`**, **`Razão Inter/Intra = 3,572`**, **`V de Cramér = 1,000`**), marcando 36,0% (estratos menos populosos + extremos numéricos) como ruído.
  - Assim que `eps` sobe para **`0,12`** ($> 0,10$), a conectividade transitiva (*connectivity*, Slide 41) cruza fronteiras categóricas e **todos os 36 grupos colapsam em 1 único cluster!**
- **O que falar:** Esse heatmap é a prova visual perfeita do conceito de *reachability* e *connectivity* do Slide 41 da aula aplicado a dados mistos reais!

#### Slide 20 — Visualização dos Clusters vs. Pontos de Ruído (`-1`) e Balanço do DBSCAN *(Integrante 4)*
- **Objetivo:** Mostrar visualmente onde estão os pontos de ruído (`-1`) e sintetizar o papel do DBSCAN frente aos demais.
- **Gráfico principal:** `graficos/13_etapa5_dbscan_clusters_ruido.png`
- **Conteúdo sugerido:**
  - **Onde o DBSCAN brilha nesta base:** detecção automática de **outliers reais (`-1`)** no extremo direito do gráfico (clientes com volume extremo de chamados e/ou atrasos) sem que esses extremos puxem os centróides dos demais clientes.
  - **Limitação em dados tabulares:** diferente de formas geométricas 2D separadas por vazio (Slide 51), bases de clientes têm densidade contínua + saltos categóricos, tornando o DBSCAN muito sensível a pequenas variações de `eps` e propenso a gerar muitos micro-estratos ou muito ruído.
- **Frase de transição para o Integrante 5:** *"Agora que vimos cada algoritmo isoladamente, o Integrante 5 vai colocar K-Means, K-Prototypes e DBSCAN lado a lado na mesma régua, abrir os perfis reais de cada grupo e traduzir tudo em regras `SE-ENTÃO` usando Árvore de Decisão."*

---

### BLOCO DO INTEGRANTE 5 — Comparação Final, Perfilamento e Árvore de Decisão (Slides 21 a 26)

#### Slide 21 — Comparação Consolidada na Régua Comum (K-Means vs. K-Prototypes vs. DBSCAN) *(Integrante 5)*
- **Objetivo:** Comparar os 3 paradigmas de forma 100% justa em métricas comuns e mostrar quanto eles concordam entre si (ARI).
- **Gráfico principal:** `graficos/14_etapa6_comparacao_algoritmos.png`
- **Tabelas de apoio:** `tabelas/11_comparacao_consolidada_algoritmos.csv` e `tabelas/12_concordancia_ari.csv`
- **Tabela pronta para o slide:**
  | Modelo | Clusters | Ruído | Silhouette (Gower) | Razão Inter/Intra (Gower) | Separação Numérica ($R^2$) | Separação Categórica (V Cramér) |
  |---|---:|---:|---:|---:|---:|---:|
  | K-Means Numérico ($k=2$) | 2 | 0% | 0,112 | 1,135 | 0,280 | 0,063 |
  | K-Means Misto OHE ($k=2$) | 2 | 0% | 0,113 | 1,137 | 0,280 | 0,074 |
  | **K-Prototypes ($k=5, \gamma=1,5$)** | **5** | **0%** | **0,114** | **1,448** | **0,431** | **0,432** |
  | DBSCAN Misto Gower | 18 | 36,0% | 0,536 | 3,572 | 0,202 | 1,000 |
  | DBSCAN Numérico 6D | 3 | 7,0% | 0,056 | 1,097 | 0,258 | 0,052 |
- **O que falar:** Mostrar o painel 3 (barras azuis vs vermelhas): K-Means só separa números; DBSCAN Gower só separa estratos categóricos puros (com 36% de ruído); **somente o K-Prototypes ($k=5, \gamma=1,5$) equilibra números (`0,43`) e categorias (`0,43`) cobrindo 100% da base em 5 grupos balanceados!**

#### Slide 22 — Perfilamento Exploratório: Box Plots das Variáveis Numéricas (K-Prototypes) *(Integrante 5)*
- **Objetivo:** Responder às "perguntas" por cluster exigidas nos Slides 7 e 11 da especificação com box plots reais.
- **Gráfico principal:** `graficos/15_etapa6_boxplots_kprototypes.png` *(apoio opcional: `graficos/17_etapa6_boxplots_kmeans.png`)*
- **Tabela de apoio:** `tabelas/13_perfil_clusters_kprototypes.csv`
- **Perguntas respondidas diretamente pelos box plots:**
  - *Onde estão as mensalidades mais altas?* → **C1 (R\$ 97,25), C2 (R\$ 95,26) e C5 (R\$ 94,93)** vs. **C3 (R\$ 65,21) e C4 (R\$ 65,45)** — divisão nítida de ~R\$ 30 puxada por Fibra Óptica!
  - *Onde há mais e menos atrasos?* → **C1** lidera em atrasos (média `1,50`), enquanto **C2** quase não atrasa (média **`0,43`**, mediana `0`!).
  - *Onde explode o volume de chamados?* → **C5** (média **`3,80`** em 90d, mediana `4`!) e **C4** (`2,24`), contra **C3** (quase zero: `0,63` em 90d!).
  - *Quem são os clientes mais antigos vs. mais recentes?* → **C1 (30,7m)** e **C3 (28,1m)** são veteranos; **C4 (18,8m)** e **C5 (19,1m)** são mais recentes.

#### Slide 23 — Mapa de Calor dos Perfis (As 5 Personas do K-Prototypes) + Outliers do DBSCAN *(Integrante 5)*
- **Objetivo:** Consolidar visualmente os perfis numéricos (Z-score) + categóricos (%) dos 5 clusters e mostrar quem são os outliers do DBSCAN.
- **Gráficos principais:** `graficos/16_etapa6_heatmap_perfis_kprototypes.png` e `graficos/18_etapa6_dbscan_ruido_vs_denso.png`
- **As 5 Personas descobertas (100% sem usar `churn`!):**
  1. **Cluster 1 (23,9%) — Fibra Veterano Mensal com Atraso:** 98,3% Fibra, R\$ 97,25, 30,7m, 74,7% Mensal, 51,2% Boleto, apenas 22,3% Débito Auto, maior média de atrasos (`1,50`).
  2. **Cluster 2 (19,1%) — Fibra Fidelizado / Protegido:** 92,5% Fibra, R\$ 95,26, **77,6% Anual/Bienal**, 56,2% Cartão, **72,4% Débito Auto**, menor média de atrasos (`0,43`).
  3. **Cluster 3 (25,5%) — Plano Básico Tranquilo:** 98,3% sem Fibra, R\$ 65,21, 28,1m, quase zero chamados (`0,63`/90d).
  4. **Cluster 4 (15,4%) — Plano Básico Recente com Atrito:** 95,3% sem Fibra, R\$ 65,45, mais recente (`18,8m`), suporte elevado (`2,24`/90d).
  5. **Cluster 5 (16,0%) — Fibra Recente em Crise de Suporte:** 90,1% Fibra, R\$ 94,93, recente (`19,1m`), **explosão de suporte (`3,80`/90d)**.
- **Outliers (`-1`) do DBSCAN 6D (`etapa6_dbscan_ruido_vs_denso.png`):** concentram desvios-padrão de **`+1,3` a `+1,5` em chamados** (mediana 4 em 90d) e **`+0,6` em atrasos** — casos operacionais críticos!

#### Slide 24 — Árvore de Decisão como Explicadora dos Clusters: Poda e Importância Gini *(Integrante 5)*
- **Objetivo:** Explicar como aplicamos a diretriz do Slide 8 (Árvore de Decisão classificando os *clusters*, sem `churn`) combinando pré-poda + pós-poda (`ccp_alpha`, Slide 48 da aula de Árvores).
- **Gráficos principais:** `graficos/19_etapa7_poda_fidelidade_vs_folhas.png` e `graficos/22_etapa7_importancia_variaveis.png`
- **Números exatos:**
  - **K-Means ($k=2$):** sem poda `55 folhas` (CV `99,1%`) → podada **`5 folhas`, `depth=3`, CV `97,4%`**! Importância Gini: **100% nos chamados** (`chamados_60d = 83,1%`, `90d = 9,1%`, `30d = 7,8%`).
  - **K-Prototypes ($k=5$):** sem poda `475 folhas` (overfitting!) → podada **`10 folhas`, `depth=4`, `ccp_alpha=0,0098`, CV `78,5%`**! Importância Gini: combina **`fibra_optica` (`37,7%`) + `chamados_90d/60d/30d` (`51,7%`) + `tipo_contrato_Mensal` (`8,1%`) + `debito_automatico` (`2,6%`)**.
  - **DBSCAN Gower:** 100% da importância Gini nas 4 variáveis categóricas (`debito_automatico`, `fibra_optica`, `tipo_contrato`, `forma_pagamento`).
- **O que falar:** O gráfico de Importância Gini (`22_etapa7_importancia_variaveis.png`) é a síntese visual definitiva de todo o projeto: mostra em 1 segundo o que cada algoritmo "enxergou" na base!

#### Slide 25 — Árvore Podada e Regras `SE-ENTÃO` Extraídas (Perfis Interpretáveis) *(Integrante 5)*
- **Objetivo:** Mostrar a árvore visual e as regras `SE-ENTÃO` extraídas em Python no formato do Slide 51 da aula de Árvores.
- **Gráfico principal:** `graficos/20_etapa7_arvore_kprototypes.png` *(apoio complementar: `graficos/21_etapa7_arvore_kmeans.png`)*
- **Tabelas de apoio:** `tabelas/16_regras_arvore_kprototypes.csv`, `tabelas/17_regras_arvore_kmeans.csv`, `tabelas/18_regras_arvore_dbscan_outliers_6d.csv`
- **Principais Regras `SE-ENTÃO` (K-Prototypes — 100% sem usar `churn`):**
  - **Perfil C1 — Fibra Mensal (`R01`, 960 cli, `80,6%` pureza):** `SE fibra_optica == Sim E chamados_60d <= 1,5 E tipo_contrato == 'Mensal' ENTÃO Cluster 1`
  - **Perfil C2 — Fibra Fidelizado (`R04`, 412 cli, `82,8%` pureza):** `SE fibra_optica == Sim E chamados_60d <= 1,5 E tipo_contrato != 'Mensal' E debito_automatico == Sim ENTÃO Cluster 2`
  - **Perfil C3 — Básico Tranquilo (`R05`, 1.102 cli, `94,2%` pureza):** `SE fibra_optica == Não E chamados_90d <= 1,5 E chamados_30d <= 0,5 ENTÃO Cluster 3`
  - **Perfil C4 — Básico em Atrito (`R07`, 770 cli, `76,2%` pureza):** `SE fibra_optica == Não E chamados_90d > 1,5 E chamados_60d > 0,5 ENTÃO Cluster 4`
  - **Perfil C5 — Fibra em Crise (`R09`, 430 cli, `95,6%` pureza):** `SE fibra_optica == Sim E chamados_60d > 1,5 E chamados_30d > 1,5 ENTÃO Cluster 5`
- **Bônus — Regras de Outliers do DBSCAN 6D (Pureza 100%):**
  - `SE chamados_60d > 2,5 E chamados_30d > 2,5 ENTÃO Outlier (-1)` (**125 cli, `100,0%` pureza!**)
  - `SE chamados_60d <= 2,5 E atrasos_6m > 3,5 ENTÃO Outlier (-1)` (**56 cli, `100,0%` pureza!**)

#### Slide 26 — Conclusões Finais, Refinamentos e Recomendação Estratégica *(Integrante 5)*
- **Objetivo:** Fechar a apresentação respondendo qual algoritmo recomendar, o que os refinamentos ensinaram e como a empresa pode agir com os perfis descobertos.
- **Conteúdo sugerido:**
  1. **Rigor não-supervisionado:** 100% executado sem `churn` (auditado por 26 testes automatizados).
  2. **Recomendação prática combinada:**
     - **K-Prototypes ($k=5, \gamma=1,5$)** como **motor principal de segmentação de clientes**, por equilibrar variáveis numéricas (`R² = 0,431`) e categóricas (`V = 0,432`) com 5 perfis claros e acionáveis.
     - **DBSCAN 6D** como **detector complementar de alertas extremos (`-1`)**, isolando casos críticos de suporte (`3+` chamados/30d) e inadimplência (`4+` atrasos/6m) com 100% de pureza nas regras.
     - **K-Means** como excelente **baseline numérico rápido** (alta estabilidade `ARI = 0,9993` com `k-means++`, `n_init=20`), porém limitado para dados mistos.
  3. **Valor dos refinamentos explorados:** normalização Z-score eliminou distorção de 370×; teste de janelas incrementais revelou o peso dominante da colinearidade de chamados; calibração de $\gamma$ elevou a Silhouette Gower em +31%; poda da árvore reduziu 475 → 10 folhas preservando regras de até 95,6% de pureza.
  4. **Ações de negócio sugeridas pelos perfis (sem precisar de rótulo de churn):**
     - *Cluster 5 (Fibra em Crise):* força-tarefa técnica proativa de suporte.
     - *Cluster 1 (Fibra Mensal com Atraso):* campanha de migração para contrato Anual + Débito Automático (migrando clientes para o perfil do *Cluster 2*).
     - *Cluster 4 (Básico Recente com Atrito):* acompanhamento de onboarding/qualidade técnica nos primeiros meses.
     - *Outliers DBSCAN (`-1`):* fila prioritária imediata de retenção/auditoria operacional.

---

## Parte 2 — Catálogo Completo dos Materiais na Pasta `apresentacao/`

### Gráficos (`apresentacao/graficos/` — 22 arquivos PNG em 180 DPI)
- **Integrante 1:** `01_etapa1_escalas_antes_depois.png`, `02_etapa1_correlacao_chamados.png`, `03_etapa2_validacao_metricas_sintetico.png`
- **Integrante 2:** `04_etapa3_kmeans_5metricas.png`, `05_etapa3_kmeans_variacao_parametrica.png`, `06_etapa3_kmeans_pca_clusters.png`
- **Integrante 3:** `07_etapa4_kprototypes_5metricas.png`, `08_etapa4_kprototypes_variacao_gamma.png`, `09_etapa4_kprototypes_pca_clusters.png`
- **Integrante 4:** `10_etapa5_dbscan_kdistance.png`, `11_etapa5_dbscan_grid_heatmap_numerico.png`, `12_etapa5_dbscan_grid_heatmap_gower.png`, `13_etapa5_dbscan_clusters_ruido.png`
- **Integrante 5:** `14_etapa6_comparacao_algoritmos.png`, `15_etapa6_boxplots_kprototypes.png`, `16_etapa6_heatmap_perfis_kprototypes.png`, `17_etapa6_boxplots_kmeans.png`, `18_etapa6_dbscan_ruido_vs_denso.png`, `19_etapa7_poda_fidelidade_vs_folhas.png`, `20_etapa7_arvore_kprototypes.png`, `21_etapa7_arvore_kmeans.png`, `22_etapa7_importancia_variaveis.png`

### Tabelas (`apresentacao/tabelas/` — 18 arquivos CSV prontos)
- `01_` a `03_` (Integrante 1) | `04_` a `05_` (Integrante 2) | `06_` a `08_` (Integrante 3) | `09_` a `10_` (Integrante 4) | `11_` a `18_` (Integrante 5).

### Documentação Adicional
- Checklist de conformidade com a especificação do professor: [checklist_requisitos_professor.md](checklist_requisitos_professor.md)
- Resumos individuais de estudo: [integrante_1.md](resumo_por_integrante/integrante_1.md), [integrante_2.md](resumo_por_integrante/integrante_2.md), [integrante_3.md](resumo_por_integrante/integrante_3.md), [integrante_4.md](resumo_por_integrante/integrante_4.md), [integrante_5.md](resumo_por_integrante/integrante_5.md)
- Diário completo de decisões técnicas do projeto: [../docs/diario_decisoes.md](../docs/diario_decisoes.md)
- Notebook executável consolidado: [../notebooks/miniprojeto3_clustering_churn.ipynb](../notebooks/miniprojeto3_clustering_churn.ipynb)
