# Diário de Decisões Técnicas — Mini-Projeto 3 (Clustering)

Registro cronológico e auditável de **todas as decisões tomadas, suas justificativas, a fundamentação teórica nos slides da disciplina e os resultados reais observados**.

---

## Etapa 1 — Estruturação do Ambiente, Base Real do MP1 e Garantia 100% Não-Supervisionada

**Responsável na equipe:** Integrante 1  
**Módulo principal:** `src/data_prep.py` | **Testes:** `tests/test_data_prep.py`  
**Referências dos slides:** Especificação MP3 (Slides 6, 7 e 8) e Aula de Clustering (Slides 4–11).

### Decisão 1.1 — Base de entrada e escolha da coorte principal ($n = 4.976$)
- **O que fizemos:** Copiamos para `data/input/churn_imputed.csv` a saída tratada e imputada produzida pelo grupo no Miniprojeto 1 (verificamos que o conteúdo é idêntico entre `churn-mp1.0` e `churn-mp2.0`: 4.990 linhas × 33 colunas). Filtramos a **coorte principal (`coorte == 'principal'`)**, resultando em **4.976 clientes**.
- **Por quê:** Os 14 registros de `coorte == 'novos'` têm menos de 60 dias de histórico no corte, logo não possuem exposição completa nas janelas de suporte de 60 e 90 dias (`chamados_60d`, `chamados_90d`). Mantendo a coorte principal, evitamos distorções artificiais nessas features e preservamos 100% de consistência metodológica com os MPs 1 e 2.

### Decisão 1.2 — Remoção estrita do rótulo `churn` e de metadados (Regra Eliminatória)
- **O que fizemos:** Removemos **23 colunas** não autorizadas, incluindo obrigatoriamente **`churn`** e **`data_ocorrencia_churn`** (vazamento direto do rótulo), além de identificadores, datas operacionais, flags `imputed_*`, `coorte`, `partition` e `source_rows`. Implementamos a função `assert_strictly_unsupervised()` e testes unitários que bloqueiam qualquer matriz contendo `churn` ou colunas proibidas.
- **Por quê:** O Slide 7 da especificação determina explicitamente que o problema deve ser resolvido de forma **não-supervisionada** (*"AVISO: Se o projeto for resolvido de maneira supervisionada será desconsiderado e receberá nota zero"*).
- **Detalhamento completo das 23 colunas removidas (justificativa item a item na coorte principal, $n = 4.976$):**
  1. **Alvo e vazamento direto (2 colunas — remoção obrigatória sob pena de nota zero):**
     - `churn` (3.213 = `0`, 1.763 = `1`): rótulo supervisionado proibido pela especificação.
     - `data_ocorrencia_churn` (3.213 `NaN`, 1.763 com data): revela diretamente quem cancelou.
  2. **Identificadores únicos (2 colunas):**
     - `id_cliente` (4.976 valores únicos): código de identificação, sem significado comportamental.
     - `source_rows` (4.976 valores únicos): rastreio da linha original do CSV bruto criado na auditoria do MP1.
  3. **Colunas constantes — variância zero na coorte principal (4 colunas):**
     - `data_corte` (100% `'2026-09-21'`), `coorte` (100% `'principal'`), `exposicao_completa_30d` (100% `True`), `exposicao_completa_60d` (100% `True`). Como são idênticas para todos os clientes, não distinguem grupos e têm distância zero.
  4. **Redundância perfeita com `tempo_cliente_meses` (2 colunas):**
     - `tempo_cliente_dias`: correlação linear exata de **1,00000** com `tempo_cliente_meses` (mantê-la dobraria o peso de tempo de casa na distância).
     - `data_aquisicao_cliente`: com `data_corte` fixa, equivale exatamente a `data_corte - tempo_cliente_dias` (71 valores distintos, idêntico a `tempo_cliente_dias`).
  5. **Metadados de engenharia e auditoria do MP1 (13 colunas):**
     - `partition` (`train`: 3.980; `test`: 996): sorteio aleatório 80/20 usado apenas para validar a imputação no MP1; não é atributo do cliente.
     - `status_suporte` (`registrado`: 3.908; `sem_chamados`: 1.045; `cronologia_inconsistente`: 23): flag de qualidade de registro (ter 0 chamados já está em `chamados_*`, e os 23 casos inconsistentes são artefato de log, não perfil de cliente).
     - `exposicao_completa_90d` (`True`: 4.948; `False`: 28): apenas 0,56% de casos com 2 meses de casa (informação já contida em `tempo_cliente_meses`).
     - **10 flags `imputed_*`** (`imputed_tempo_cliente_meses`, `imputed_mensalidade_rs`, `imputed_atrasos_6m`, `imputed_chamados_30d`, `imputed_chamados_60d`, `imputed_chamados_90d`, `imputed_tipo_contrato`, `imputed_forma_pagamento`, `imputed_fibra_optica`, `imputed_debito_automatico`): 3 são 100% zero e as outras 7 indicam apenas onde houve preenchimento de valor ausente no MP1 (0,4% a 2,6% das linhas). Mantê-las faria o clustering agrupar clientes por "falha de preenchimento no cadastro" em vez de comportamento real.
- **Resultado validado:** A base exportada (`data/processed/churn_unsupervised_base.csv`) possui exatamente **4.976 linhas × 10 colunas** e **0 valores ausentes**:
  - **6 numéricas:** `tempo_cliente_meses`, `mensalidade_rs`, `atrasos_6m`, `chamados_30d`, `chamados_60d`, `chamados_90d`
  - **2 categóricas:** `tipo_contrato`, `forma_pagamento`
  - **2 binárias:** `fibra_optica`, `debito_automatico`

### Decisão 1.3 — Padronização das variáveis numéricas (`StandardScaler` e comparação com `MinMaxScaler`)
- **O que observamos antes da normalização** (`reports/tables/etapa1_estatisticas_numericas.csv` e `reports/figures/etapa1_escalas_antes_depois.png`):
  | Variável | Mín | Mediana | Média | Desvio-Padrão | Máx | Amplitude |
  |---|---:|---:|---:|---:|---:|---:|
  | `tempo_cliente_meses` | 2,00 | 21,00 | 24,78 | 15,50 | 72,00 | 70,00 |
  | `mensalidade_rs` | 49,90 | 86,09 | 83,41 | 18,31 | 136,42 | 86,52 |
  | `atrasos_6m` | 0,00 | 1,00 | 1,05 | 0,95 | 5,00 | 5,00 |
  | `chamados_30d` | 0,00 | 0,00 | 0,58 | 0,80 | 7,00 | 7,00 |
  | `chamados_60d` | 0,00 | 1,00 | 1,14 | 1,13 | 9,00 | 9,00 |
  | `chamados_90d` | 0,00 | 1,00 | 1,71 | 1,43 | 10,00 | 10,00 |
- **Por quê normalizar é obrigatório (Slide 8):** Sem padronização, a variância de `mensalidade_rs` ($18,31^2 \approx 335,3$) é **~371× maior** que a de `atrasos_6m` ($0,95^2 \approx 0,90$) e **~524× maior** que a de `chamados_30d` ($0,80^2 = 0,64$). Na distância Euclidiana, `mensalidade_rs` e `tempo_cliente_meses` dominariam quase completamente a formação dos clusters.
- **Escolha:** Adotamos **`StandardScaler` (Z-score: média 0, desvio-padrão 1)** como padrão principal (preserva a geometria relativa de outliers sem comprimir os dados normais como ocorre no MinMax quando há extremos como 7–10 chamados), e preparamos também a visão **`MinMaxScaler` `[0, 1]`** para comparações controladas com variáveis binárias/One-Hot.

### Decisão 1.4 — Preparação de múltiplas visões para os 3 algoritmos
- **`numeric_scaled` (4.976 × 6):** somente as 6 numéricas padronizadas — base clássica para **K-Means** e **DBSCAN** numéricos (alinhado ao notebook Kaggle citado no Slide 10).
- **`mixed_encoded_zscore` e `mixed_encoded_minmax` (4.976 × 14):** 6 numéricas escalonadas + 2 binárias `{0,1}` + One-Hot Encoding completo (sem `drop_first` para manter simetria nas distâncias) de `tipo_contrato` (3 colunas) e `forma_pagamento` (3 colunas) — permite testar nas Etapas 3 e 5 o impacto de incluir categóricas codificadas em K-Means e DBSCAN.
- **`kprototypes_native` (4.976 × 10):** 6 numéricas padronizadas + 4 atributos categóricos nativos (`tipo_contrato`, `forma_pagamento`, `fibra_optica` como `"Sim"`/`"Nao"`, `debito_automatico` como `"Sim"`/`"Nao"`, índices `[6, 7, 8, 9]`). Tratar as duas binárias como categóricas no K-Prototypes evita médias artificiais (como "0,63 de fibra óptica") e utiliza a dissimilaridade de **Simple Matching** (K-Modes) com o parâmetro $\gamma$.

### Decisão 1.5 — Diagnóstico de multicolinearidade nas janelas de chamados (`raw` vs. `incremental`)
- **O que descobrimos** (`reports/figures/etapa1_correlacao_chamados.png`):
  - Nas janelas acumuladas originais (`chamados_30d <= chamados_60d <= chamados_90d`), há forte redundância:
    - $\text{corr}(\text{30d}, \text{60d}) = 0,747$
    - $\text{corr}(\text{60d}, \text{90d}) = 0,830$
    - $\text{corr}(\text{30d}, \text{90d}) = 0,622$
  - Isso significa que um chamado aberto nos últimos 30 dias entra **três vezes** na distância Euclidiana, dando peso excessivo ao suporte recente.
  - Ao construir a visão alternativa com **incrementos disjuntos** (`chamados_30d`, `chamados_31_60d = 60d - 30d`, `chamados_61_90d = 90d - 60d`), **a correlação entre os períodos cai para 0,05–0,06** (praticamente zero!), preservando 100% da informação original (verificado por teste: soma exata = `chamados_90d`, todos $\ge 0$).
- **Como usaremos isso:** Manteremos **ambas as visões** para testar nas Etapas 3–5 se eliminar essa contagem tripla melhora as métricas de clustering e a nitidez dos perfis.

### Distribuição das variáveis categóricas e binárias na coorte principal ($n = 4.976$)
- `tipo_contrato`: **Mensal 55,59%** (2.766) | **Anual 24,06%** (1.197) | **Bienal 20,36%** (1.013)
- `forma_pagamento`: **Boleto 39,73%** (1.977) | **Cartão 34,75%** (1.729) | **Pix 25,52%** (1.270)
- `fibra_optica`: **Sim 56,79%** (2.826) | **Não 43,21%** (2.150)
- `debito_automatico`: **Não 60,35%** (3.003) | **Sim 39,65%** (1.973)

---

## Etapa 2 — Módulo de Métricas Não-Supervisionadas, Votação de $k$ e Distâncias Intra/Inter-Cluster

**Responsável na equipe:** Integrante 1 (Parte B)  
**Módulo principal:** `src/metrics.py` | **Testes:** `tests/test_metrics.py`  
**Referências dos slides:** Especificação MP3 (Slide 7 — artigo/GitHub *Are You Still Using the Elbow Method?*) e Aula de Clustering (Slides 20–23 — Relação *Within-Between* e Elbow).

### Decisão 2.1 — Implementação das 5 métricas exigidas para escolha de $k$
1. **Elbow (Inércia / SSE / Custo):** mede a soma das distâncias quadráticas dos pontos até seus centróides. Como sempre cai quando $k$ aumenta, implementamos a detecção geométrica do "cotovelo" (`detect_elbow_k`, método Kneedle: ponto mais afastado abaixo da reta que liga o primeiro ao último ponto da curva normalizada), tornando o voto do Elbow objetivo e reprodutível (além da inspeção visual).
2. **Silhouette Score (`silhouette_score`):** varia de $-1$ a $+1$ (**maior é melhor**). Compara para cada cliente quão próximo ele está do próprio cluster ($a$) versus do cluster vizinho mais próximo ($b$): $s = (b - a) / \max(a, b)$. Implementado tanto para espaço Euclidiano quanto para **matrizes de distância pré-computadas** (Gower / K-Prototypes).
3. **Calinski-Harabasz (`calinski_harabasz_score`):** razão entre a dispersão **entre** clusters (*Between*) e a dispersão **dentro** dos clusters (*Within*), ajustada pelo número de clusters (**maior é melhor**).
4. **Davies-Bouldin (`davies_bouldin_score`):** mede a "semelhança" média entre cada cluster e o seu vizinho mais parecido (soma das dispersões internas dividida pela distância entre centróides). Quanto **menor** (mais próximo de 0), melhor.
5. **BIC (*Bayesian Information Criterion*):** implementado seguindo **fielmente a formulação do notebook de referência do Slide 7** (*Are You Still Using the Elbow Method?* — Samuele Mazzanti / Pelleg & Moore, 2000):
   $$\text{BIC} = \ln L - \frac{p}{2}\ln n$$
   - *Atenção à convenção de sinal:* nesta formulação (baseada em log-verossimilhança menos penalidade pelo número de parâmetros $p$), **valores MAIORES de BIC são melhores** (ao contrário do $-2\ln L + p\ln n$ usado no `GaussianMixture.bic`, onde menor é melhor). Documentar essa convenção evita interpretações invertidas.

### Decisão 2.2 — Critério de votação pela maioria e desempate transparente (`vote_best_k`)
- **O que fizemos:** Cada uma das 5 métricas vota no seu melhor $k$ (Elbow = joelho geométrico; Silhouette = máx; Calinski-Harabasz = máx; Davies-Bouldin = mín; BIC = máx). Vence o $k$ com maior número de votos (conforme diretriz do Slide 7).
- **Regra de desempate:** Caso haja empate exato no número de votos entre dois ou mais valores de $k$, o critério transparente de desempate escolhe o $k$ empatado com **maior Silhouette Score**, registrando explicitamente a ocorrência de empate na saída (`is_tie=True`).

### Decisão 2.3 — Distâncias Intra-cluster ($S_w$) e Inter-cluster ($S_b$) + Suporte a Dados Mistos e Ruído
- **Alinhamento teórico (Slides 20–21 da aula):** Implementamos `compute_intra_inter_distances()` medindo:
  - **Intra-cluster (compactação / *Within* — menor é melhor):** distância média ao centróide (`intra_centroid_mean`) e distância média par-a-par dentro do mesmo cluster (`intra_pairwise_mean`), além do resumo individual por cluster.
  - **Inter-cluster (separação / *Between* — maior é melhor):** distância média e mínima entre centróides (`inter_centroid_mean`, `inter_centroid_min`) e distância média par-a-par entre pontos de clusters diferentes (`inter_pairwise_mean`, `inter_pairwise_min_pair`).
  - **Razão Inter / Intra:** sintetiza em um único índice a relação *Alto Between / Baixo Within* dos slides.
- **Distâncias mistas (para Etapa 4 — K-Prototypes):** Implementamos tanto a **distância de Gower** (em $[0, 1]$, padrão da literatura para dados mistos) quanto a **dissimilaridade exata do K-Prototypes** (Slide 35: $d_{\text{num}}^2 + \gamma\, d_{\text{cat}}$).
- **Tratamento de ruído (para Etapa 5 — DBSCAN):** Quando há rótulo `-1` (ruído), contabilizamos `noise_count` e `noise_pct` separadamente e calculamos as métricas internas apenas sobre os clusters válidos (`exclude_noise=True`), retornando `NaN` de forma segura caso haja menos de 2 clusters.

### Validação Controlada da Etapa 2 (Base Sintética com $k_{\text{real}} = 4$)
- Antes de rodar nos dados reais de clientes, validamos o módulo em uma nuvem controlada de 600 pontos com **4 grupos reais conhecidos** (`reports/tables/etapa2_validacao_sintetica.csv` e `reports/figures/etapa2_validacao_metricas_sintetico.png`):
  - **Resultado da votação:** **5/5 votos em $k = 4$** (Elbow = 4, Silhouette = 0,7705 em 4, Calinski-Harabasz = 5.629,7 em 4, Davies-Bouldin = 0,3241 em 4, BIC = -2.151,8 em 4).
  - **Nota didática observada nos testes:** Também confirmamos experimentalmente a limitação clássica do Elbow citada por Mazzanti — quando a janela de $k$ testada é curta demais (`k = 2..7` em grupos assimétricos), o método geométrico do Elbow oscila, reforçando exatamente por que o projeto exige o conjunto das **5 métricas**.

---

## Etapa 3 — Experimento 1: K-Means (Escolha de $k$ e Variação Paramétrica)

**Responsável na equipe:** Integrante 2  
**Módulo principal:** `src/kmeans_exp.py` | **Testes:** `tests/test_kmeans_exp.py`  
**Referências dos slides:** Especificação MP3 (Slides 3, 7, 8 e 10) e Aula de Clustering (Slides 8–23).

### Decisão 3.1 — Escolha de $k$ pelas 5 métricas (`k = 2..10`) na visão numérica padronizada
- **Resultados da votação (`numeric_scaled`, 6 variáveis numéricas Z-score, `init='k-means++'`, `n_init=20`):**
  - Elbow (joelho geométrico): **$k = 5$** (`SSE = 14.994`)
  - Silhouette: **$k = 2$** (`0,2807` — queda abrupta para `0,1905` em $k=3$)
  - Calinski-Harabasz: **$k = 2$** (`1.933,70`)
  - Davies-Bouldin: **$k = 5$** (`1,389` vs `1,433` em $k=2$)
  - BIC (referência Mazzanti): **$k = 10$** (`-52.230` — em distribuições reais não-esféricas, o BIC de K-Means tende a crescer até o limite testado)
  - **Decisão transparente:** Empate `2 × 2` entre $k=2$ e $k=5$; pelo critério pré-definido de desempate pela maior Silhouette, vence **$k = 2$** (`Silhouette = 0,2807`, `CH = 1.933,7`, `DB = 1,433`).
- **Tamanhos e distâncias Intra/Inter-cluster no K-Means ($k = 2$):**
  - **Cluster 1:** 1.501 clientes (30,2%) — `intra_centroid = 2,147`
  - **Cluster 2:** 3.475 clientes (69,8%) — `intra_centroid = 1,901`
  - **Globais (Euclidiana):** Intra média ao centróide = `1,975`, Inter entre centróides = `2,824` (`Razão Inter/Intra = 1,430`); par-a-par: Intra = `2,718`, Inter = `3,930` (`Razão = 1,446`).
  - **Avaliação na distância mista comum (Gower 10 variáveis):** Silhouette Gower = `0,1121`, Razão Inter/Intra Gower = `1,1346` (baixa na métrica mista justamente porque o K-Means numérico não enxerga as 4 variáveis categóricas!).

### Decisão 3.2 — Variação Paramétrica 1: Efeito da Inicialização (`random` vs `k-means++`, Slides 16–18)
- Testamos 15 sementes independentes (`reports/tables/etapa3_kmeans_sensibilidade_inicializacao.csv`):
  - **`k-means++` (`n_init = 1`):** em 1 das 15 execuções caiu em mínimo local ruim (`inércia máx = 26.327` vs ótimo `21.498`; `ARI médio = 0,8609`; `ARI mín = -0,0002`), comprovando na prática o alerta dos Slides 16–18!
  - **`k-means++` (`n_init = 10` e `20`):** estabilidade praticamente determinística (`ARI = 0,9980` e **`0,9993`**; `inércia = 21.498,31 ± 0,01`) e convergência mais rápida (`6,67` iterações médias vs `11,73` em `random n_init=1`).
- **Escolha:** Fixar `init='k-means++'` e `n_init=20`.

### Decisão 3.3 — Variação Paramétrica 2: Comparação entre Representações dos Dados (4 Visões)
- **`mixed_encoded_zscore` (14 cols — numéricas Z-score + binárias/OHE `{0,1}`):** elege o mesmo $k = 2$, mas a Silhouette Euclidiana cai para `0,2166` e o **ARI com o K-Means puramente numérico é `0,9330`!** Ou seja, como as dummies `{0,1}` têm variância $\le 0,25$ contra variância `1,0` das numéricas em Z-score, o K-Means praticamente **ignora as variáveis categóricas**.
- **`mixed_encoded_minmax` (14 cols — tudo em `[0, 1]`):** acontece o extremo oposto — numéricas comprimidas em `[0, 1]` têm variância ~`0,04`, fazendo as dummies dominarem e empurrarem 3/5 métricas para $k = 10$ (fragmentando pelas combinações discretas de contrato/pagamento).
- **`numeric_incremental_scaled` (chamados disjuntos 0–30d, 31–60d, 61–90d):** removendo a contagem tripla de chamados (Etapa 1), o eixo dominante de suporte enfraquece (Silhouette máxima cai de `0,281` para `0,176` em $k=7$, ARI vs padrão = `0,1052`). Isso prova que o K-Means padrão ($k=2$) separa prioritariamente clientes por **intensidade acumulada de suporte** (eixo PC1 = 42,9% da variância).
- **Conclusão de transição para a Etapa 4:** O dilema de escala entre Z-score (ignora categóricas) e MinMax (esmaga numéricas) no K-Means demonstra exatamente **por que precisamos do K-Prototypes** em bases mistas!

---

## Etapa 4 — Experimento 2: K-Prototypes (Dados Mistos Nativos e Calibração de $\gamma$)

**Responsável na equipe:** Integrante 3  
**Módulo principal:** `src/kprototypes_exp.py` | **Testes:** `tests/test_kprototypes_exp.py`  
**Referências dos slides:** Especificação MP3 (Slides 5, 7 e 10 — Huang 1997) e Aula de Clustering (Slides 30–37 — K-Modes, Simple Matching e K-Prototypes).

### Decisão 4.1 — Escolha de $k$ pelas 5 métricas (`k = 2..10`) sobre dados mistos nativos
- Aplicamos `KPrototypes` diretamente sobre as 6 numéricas padronizadas + 4 categóricas/binárias nativas (`tipo_contrato`, `forma_pagamento`, `fibra_optica`, `debito_automatico`), usando inicialmente o `gamma` padrão da biblioteca (`0,5 * DP_médio = 0,5`).
- **Resultados da votação (5 métricas — `reports/figures/etapa4_kprototypes_5metricas.png`):**
  - Elbow (custo misto K-Prototypes): **$k = 5$** (`custo = 19.017,3`)
  - Silhouette (Distância mista de Gower): $k = 3$ (`0,1777`)
  - Calinski-Harabasz (base mista): $k = 2$ (`1.387,0`)
  - Davies-Bouldin (base mista): **$k = 5$** (`1,711`)
  - BIC (referência Mazzanti): $k = 10$ (`-123.380`)
  - **Vencedor por maioria direta (sem empate):** **$k = 5$** (2/5 votos).
- *Comparação com janelas incrementais:* na visão incremental (`kprototypes_incremental_native`), há empate `k = [2, 7]` (desempate por Silhouette Gower = `0,2716` em $k = 2$), confirmando novamente como as janelas acumuladas reforçam a estrutura de suporte.

### Decisão 4.2 — Estudo Paramétrico de $\gamma$ (`gamma`) e Cruzamento Perfeito Numérico vs. Categórico
- Testamos 8 valores de $\gamma \in \{0,10; 0,25; 0,50; 0,75; 1,00; 1,50; 2,00; 3,00\}$ em $k = 5$ (`reports/tables/etapa4_kprototypes_variacao_gamma.csv` e `reports/figures/etapa4_kprototypes_variacao_gamma.png`):
  | `gamma` ($\gamma$) | Separação Numérica ($R^2$) | Separação Categórica (V de Cramér) | Silhouette Gower | Razão Inter/Intra Gower |
  |---:|---:|---:|---:|---:|
  | 0,10 | 0,499 | 0,232 | 0,0738 | 1,290 |
  | 0,50 *(padrão `kmodes`)* | 0,497 | 0,248 | 0,0872 | 1,316 |
  | 1,00 *(heurística Slide 35: média dos DPs)* | 0,457 | 0,365 | 0,0909 | 1,386 |
  | **1,50 *(selecionado — equilíbrio ótimo)*** | **0,431** | **0,432** | **0,1141** | **1,448** |
  | 2,00 | 0,408 | 0,476 | 0,1334 | 1,488 |
  | 3,00 | 0,351 | 0,556 | 0,2040 | 1,600 |
- **Descoberta marcante (validação empírica de Huang, 1997 e Slides 35–36):** Conforme $\gamma$ sobe de `0,10` para `3,00`, a separação numérica cai monotonicamente (`0,499 → 0,351`) enquanto a associação categórica sobe monotonicamente (`0,232 → 0,556`). As duas curvas se **cruzam exatamente em $\gamma = 1,50$** (`R² = 0,431` e `Cramér's V = 0,432`), evitando tanto subutilizar categóricas (`gamma <= 0,5`) quanto ignorar numéricas (`gamma >= 3,0`)!
- **Clusters formados em $k = 5, \gamma = 1,50$:** extremamente balanceados (`23,9%`, `19,1%`, `25,5%`, `15,4%`, `16,0%`), com altíssima separação de `fibra_optica` (`V = 0,909`), `debito_automatico` (`V = 0,348`), `tipo_contrato` (`V = 0,261`) e `forma_pagamento` (`V = 0,212`), além de **Razão Inter/Intra Gower = `1,448`** (muito acima do K-Means, que ficou em `1,135`).

### Decisão 4.3 — Sensibilidade à Inicialização (`Cao` vs. `Huang`)
- Com `n_init = 1` em 5 sementes (`reports/tables/etapa4_kprototypes_inicializacao_cao_huang.csv`), o K-Prototypes mostra sensibilidade moderada à inicialização (`ARI médio = 0,545–0,554` em `Cao` e `0,562–0,722` em `Huang`, sendo `Huang` ligeiramente menor em custo médio). Isso justifica usar múltiplas reinicializações (`n_init >= 5`) no modelo final.

---

## Etapa 5 — Experimento 3: DBSCAN (Densidade, `minPts`, Gráfico *k-distance* e Variação de `eps`)

**Responsável na equipe:** Integrante 4  
**Módulo principal:** `src/dbscan_exp.py` | **Testes:** `tests/test_dbscan_exp.py`  
**Referências dos slides:** Especificação MP3 (Slides 4, 7, 9 e 10) e Aula de Clustering (Slides 38–51 e 54).

### Decisão 5.1 — Heurísticas de `minPts` (`min_samples`) e Gráficos *k-distance* (Slides 44–49)
- Aplicamos rigorosamente as heurísticas da aula (`minPts >= D + 1`, `minPts = 2·D` e valores mais altos para $n = 4.976$):
  - **Espaço Numérico 6D ($D = 6$, Euclidiana Z-score):** testamos `minPts` $\in \{7, 12, 20, 30, 50\}$. Os cotovelos automáticos nos gráficos *k-distance* (`reports/figures/etapa5_dbscan_kdistance.png`) localizaram a região de transição em:
    - `minPts = 7` → `eps ≈ 1,22` | `minPts = 12` → `eps ≈ 1,37` | `minPts = 20` → `eps ≈ 1,56` | `minPts = 30` → `eps ≈ 1,68` | `minPts = 50` → `eps ≈ 1,79`.
  - **Dados Mistos 10D ($D = 10$, Distância de Gower em `[0, 1]`):** testamos `minPts` $\in \{11, 20, 30, 50, 80\}$. Os cotovelos *k-distance* localizaram `eps` em **`0,072` a `0,146`**.

### Decisão 5.2 — Grade Paramétrica `(eps × min_samples)` e Transições de Fase Descobertas
1. **Cenário A — DBSCAN Numérico 6D (`reports/tables/etapa5_dbscan_grade_numerica.csv`):**
   - Observamos uma transição de fase exata exatamente na faixa do cotovelo do *k-distance plot*:
     - Para `eps <= 0,90`: fragmentação excessiva e ruído elevado (11% a 89%).
     - Em **`eps = 1,20, min_samples = 20`** (melhor configuração não-degenerada): descobre **3 clusters naturais bem definidos** (`n = 2.789` [56,0%], `n = 1.443` [29,0%] e `n = 396` [8,0%]) + **348 clientes de ruído/outliers (`7,0%`)**, com `Silhouette = 0,1461`, `CH = 804,5`, `Intra = 2,576`, `Inter = 3,329` (`Razão = 1,292`).
     - A partir de `eps >= 1,35`: toda a nuvem se conecta em **1 único cluster gigante** (95%–99% dos clientes) restando apenas os outliers extremos!
   - *Por que `eps = 1,20` encontra 3 grupos no 6D?* Porque os atributos discretos de suporte/atrasos formam degraus de densidade separados por ~1 desvio-padrão, enquanto os **7,0% de ruído (`-1`)** capturam exatamente clientes com comportamento extremo (muitos chamados/atrasos).

2. **Cenário B — DBSCAN Misto 10D com Distância de Gower (`reports/tables/etapa5_dbscan_grade_mista_gower.csv`):**
   - **Achado matemático marcante (`reports/figures/etapa5_dbscan_grid_heatmap_gower.png`):** Como existem 10 variáveis na distância de Gower, divergir em **apenas 1 atributo categórico** soma $+0,10$ à distância!
     - Logo, para `eps <= 0,10`, o DBSCAN só conecta clientes com **exatamente a mesma combinação das 4 variáveis categóricas** ($3 \times 3 \times 2 \times 2 = 36$ combinações possíveis). Com `minPts = 11..30` e `eps = 0,08–0,10`, ele descobre **35–36 clusters** (todas as células categóricas!).
     - Com **`eps = 0,06, min_samples = 50`**, o algoritmo filtra os **18 estratos categóricos mais densos** (`Silhouette Gower = 0,5365`, `Intra = 0,0879`, `Inter = 0,3140`, **`Razão Inter/Intra = 3,57`**!), classificando os 36,0% restantes (estratos raros + extremos numéricos) como ruído (`-1`).
     - Assim que `eps` cruza **`0,12`** ($> 0,10$), pontos de estratos vizinhos se conectam por transitividade (*connectivity*, Slide 41) e **todos os 36 clusters colapsam instantaneamente em 1 único cluster!**

3. **Cenário C — Diagnóstico de Dimensionalidade (PCA 2D):**
   - No plano PCA 2D contínuo, o DBSCAN forma 1 nuvem densa principal (99,8% dos pontos válidos), confirmando a diferença entre dados sintéticos separados por vazio (Slide 51) e dados tabulares reais de clientes (nuvem contínua com degraus discretos).

---

## Etapa 6 — Comparação Consolidada dos 3 Algoritmos e Perfilamento Exploratório

**Responsável na equipe:** Integrante 5 (Parte A)  
**Módulo principal:** `src/comparison_eda.py` | **Testes:** `tests/test_comparison_eda.py`  
**Referências dos slides:** Especificação MP3 (Slides 7 e 11 — comparação, perguntas por cluster, distribuições e box plots).

### Decisão 6.1 — Quadro Comparativo na Régua Comum (Gower 10D + $R^2$ Numérico + V de Cramér)
(`reports/tables/etapa6_comparacao_algoritmos.csv` e `reports/figures/etapa6_comparacao_algoritmos.png`):

| Modelo | Clusters | Ruído (%) | Silhouette (Gower) | Razão Inter/Intra (Gower) | Separação Numérica ($R^2$) | Separação Categórica (V de Cramér) |
|---|---:|---:|---:|---:|---:|---:|
| K-Means Numérico ($k=2$) | 2 | 0,0% | 0,1121 | 1,135 | 0,280 | 0,063 |
| K-Means Misto OHE ($k=2$) | 2 | 0,0% | 0,1132 | 1,137 | 0,280 | 0,074 |
| **K-Prototypes ($k=5, \gamma=1,5$)** | **5** | **0,0%** | **0,1141** | **1,448** | **0,431** | **0,432** |
| K-Prototypes ($k=5, \gamma=1,0$) | 5 | 0,0% | 0,0909 | 1,393 | 0,457 | 0,365 |
| DBSCAN Misto Gower (`eps=0,06, minPts=50`) | 18 | 36,0% | 0,5365 | 3,572 | 0,202 | 1,000 |
| DBSCAN Numérico 6D (`eps=1,20, minPts=20`) | 3 | 7,0% | 0,0555 | 1,097 | 0,258 | 0,052 |

- **Síntese crítica:**
  - **K-Means** ($k=2$) cria uma partição binária limpa e estável baseada quase exclusivamente em suporte (ARI `0,93` entre numérico e OHE; V de Cramér categórico de apenas `0,06–0,07`).
  - **K-Prototypes** ($k=5, \gamma=1,5$) é o **melhor modelo para segmentação comercial mista**: equilibra perfeitamente separação numérica (`0,431`) e categórica (`0,432`), sem descartar clientes como ruído, produzindo 5 personas balanceadas (`15,4%` a `25,5%` cada).
  - **DBSCAN** desempenha dois papéis distintos conforme a métrica: em **Gower** isola os 18 estratos categóricos puros (`Cramér's V = 1,000`, `Silhouette = 0,537`, mas marcando 36% de ruído); no **6D Numérico** funciona como excelente **detector automático de outliers operacionais** (isolando os 7%–10% de clientes com chamados/atrasos extremos).

### Decisão 6.2 — Perfilamento Exploratório dos 5 Clusters do K-Prototypes (Box Plots + Heatmap)
(`reports/tables/etapa6_perfil_kprototypes.csv`, `etapa6_boxplots_kprototypes.png`, `etapa6_heatmap_perfis_kprototypes.png`):
1. **Cluster 1 — Fibra Veterano Mensal com Atraso (`n = 1.191`, 23,9%):** 98,3% Fibra, mensalidade alta (R\$ 97,25), mais antigo da base (30,7 meses), 74,7% Mensal, 51,2% Boleto, apenas 22,3% Débito Automático, **maior média de atrasos (`1,50`)**, baixo suporte (`1,19` em 90d).
2. **Cluster 2 — Fibra Fidelizado / Protegido (`n = 952`, 19,1%):** 92,5% Fibra, mensalidade alta (R\$ 95,26), **77,6% contrato longo** (48,8% Anual + 28,8% Bienal), 56,2% Cartão, **72,4% Débito Automático**, **menor média de atrasos da base (`0,43`, mediana 0!)**.
3. **Cluster 3 — Plano Básico Tranquilo (`n = 1.271`, 25,5%):** apenas 1,7% Fibra, mensalidade baixa (R\$ 65,21), veterano (28,1 meses), **menor volume de chamados da base (`0,08` em 30d; `0,63` em 90d)**, 58,1% Mensal, 48,9% Boleto.
4. **Cluster 4 — Plano Básico Recente com Atrito (`n = 767`, 15,4%):** apenas 4,7% Fibra, mensalidade baixa (R\$ 65,45), **mais recente (18,8 meses)**, 61,5% Mensal, 47,3% Cartão, suporte elevado para plano básico (`2,24` chamados em 90d).
5. **Cluster 5 — Fibra Recente em Crise de Suporte (`n = 795`, 16,0%):** 90,1% Fibra, mensalidade alta (R\$ 94,93), recente (19,1 meses), 57,0% Mensal, **explosão de chamados (`1,77` em 30d; `2,90` em 60d; `3,80` em 90d — mediana 4!)**.

---

## Etapa 7 — Extração de Perfis via Árvore de Decisão (`DecisionTreeClassifier`) e Regras `SE-ENTÃO`

**Responsável na equipe:** Integrante 5 (Parte B)  
**Módulo principal:** `src/decision_rules.py` | **Testes:** `tests/test_decision_rules.py`  
**Referências dos slides:** Especificação MP3 (Slide 8 — Doug Creates) e Aula de Árvores de Decisão (Slides 6, 36–48 e 51).

### Decisão 7.1 — Árvore como Explicador (*Surrogate*) + Combinação de Pré-Poda e Pós-Poda
- **Garantia não-supervisionada:** Treinamos `DecisionTreeClassifier` (critério Gini) usando os 10 atributos na **escala original** (sem `churn`!) para prever exclusivamente os **rótulos dos clusters**.
- **Impacto da Poda (Slide 48 — combinando `max_depth`, `min_samples_leaf=30` e `ccp_alpha`):**
  - **K-Means ($k=2$):** caiu de **55 folhas** sem poda (`CV = 99,1%`) para apenas **5 folhas** (`depth = 3`, **`CV = 97,4%`**) — apenas 3 cortes nas variáveis de chamados explicam 97,4% do agrupamento!
  - **K-Prototypes ($k=5$):** caiu de **475 folhas** sem poda (`CV = 89,4%`, memorização total do treino = 100%) para **10 folhas** (`depth = 4`, `ccp_alpha = 0,0098`, **`CV = 78,5%`**), gerando regras limpas e legíveis para todos os 5 perfis!
  - **DBSCAN Misto Gower:** caiu de **292 folhas** (`CV = 93,2%`) para **13 folhas** (`depth = 4`, `CV = 67,8%`), comprovando que seus clusters são puramente combinações categóricas (`debito_automatico`, `fibra_optica`, `tipo_contrato`, `forma_pagamento`).
  - **DBSCAN Outliers 6D (Denso vs. Ruído `-1`):** apenas **5 folhas** explicam os outliers com pureza de **100%** para os dois perfis extremos (`chamados_30d > 2,5` [3+ chamados no mês] e `atrasos_6m > 3,5` [4+ atrasos em 6 meses])!

### Decisão 7.2 — Principais Regras `SE-ENTÃO` Extraídas (Estilo Slide 51)
- **K-Prototypes (Principais regras de alta pureza — `reports/tables/etapa7_regras_kprototypes.csv`):**
  - **Cluster 1 (`R01`, 960 cli, pureza `80,6%`):** `SE fibra_optica == Sim E chamados_60d <= 1,50 E tipo_contrato == 'Mensal' ENTÃO Cluster 1`
  - **Cluster 2 (`R04`, 412 cli, pureza `82,8%`):** `SE fibra_optica == Sim E chamados_60d <= 1,50 E tipo_contrato != 'Mensal' E debito_automatico == Sim ENTÃO Cluster 2`
  - **Cluster 3 (`R05`, 1.102 cli, pureza `94,2%`):** `SE fibra_optica == Não E chamados_90d <= 1,50 E chamados_30d <= 0,50 ENTÃO Cluster 3`
  - **Cluster 4 (`R07`, 770 cli, pureza `76,2%`):** `SE fibra_optica == Não E chamados_90d > 1,50 E chamados_60d > 0,50 ENTÃO Cluster 4`
  - **Cluster 5 (`R09`, 430 cli, pureza `95,6%` | `R10`, 184 cli, pureza `88,0%`):** `SE fibra_optica == Sim E chamados_60d > 1,50 E chamados_30d > 1,50 ENTÃO Cluster 5`
- **K-Means (`reports/tables/etapa7_regras_kmeans.csv`):**
  - **Cluster 2 (`R03`, 3.174 cli, pureza `99,4%`):** `SE chamados_60d <= 1,50 E chamados_90d <= 2,50 ENTÃO Cluster 2`
  - **Cluster 1 (`R01`, 1.285 cli, pureza `98,3%`):** `SE chamados_60d > 1,50 E chamados_30d > 0,50 ENTÃO Cluster 1`
- **DBSCAN Outliers 6D (`reports/tables/etapa7_regras_dbscan_outliers_6d.csv`):**
  - **Outlier Suporte Agudo (`R03`, 125 cli, pureza `100,0%`):** `SE chamados_60d > 2,50 E chamados_30d > 2,50 ENTÃO Outlier (-1)`
  - **Outlier Inadimplência Crônica (`R05`, 56 cli, pureza `100,0%`):** `SE chamados_60d <= 2,50 E atrasos_6m > 3,50 ENTÃO Outlier (-1)`

---

## Etapa 8 — Consolidação do Notebook Executável, Testes Finais e Pasta `apresentacao/`

**Responsáveis:** Toda a equipe (Integrantes 1 a 5)  
**Módulos:** `src/build_notebook.py`, `src/build_presentation_kit.py` | **Testes ponta a ponta:** `tests/test_pipeline_e2e.py`

### Entregáveis Validados
1. **Jupyter Notebook consolidado e executado:** `notebooks/miniprojeto3_clustering_churn.ipynb` (gerado por `src/build_notebook.py` e executado integralmente via `nbconvert --execute`, com 0 erros, 22 figuras embutidas e reprodução ao vivo dos modelos finais).
2. **Pasta `apresentacao/` completa (sem gerar PPT/PDF final, conforme solicitado):**
   - `apresentacao/GUIA_APRESENTACAO.md`: documento-mestre que explica o projeto do zero e fornece roteiro sequencial de 26 slides dividido entre **Integrante 1** a **Integrante 5**.
   - `apresentacao/checklist_requisitos_professor.md`: rastreamento item a item dos requisitos do PDF da especificação.
   - `apresentacao/resumo_por_integrante/integrante_{1..5}.md`: 5 fichas individuais de estudo, gráficos, números-chave, transições e perguntas prováveis da banca.
   - `apresentacao/graficos/`: 22 gráficos PNG em 180 DPI numerados na ordem exata dos slides (`01_` a `22_`).
   - `apresentacao/tabelas/`: 18 tabelas CSV numeradas (`01_` a `18_`).
3. **Auditoria automatizada (`pytest`):** todos os testes unitários e ponta a ponta passaram, confirmando ausência absoluta de `churn` em toda a cadeia analítica, integridade do notebook executado e completude da pasta `apresentacao/`.





