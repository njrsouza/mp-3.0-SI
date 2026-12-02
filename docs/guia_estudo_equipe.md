# Guia de Estudo da Equipe — Mini-Projeto 3 (5 Integrantes)

Este documento cresce automaticamente a cada etapa concluída. Ele foi escrito **partindo do zero** para que cada integrante entenda exatamente **o que apresentar, por que cada decisão foi tomada e quais perguntas pode responder** na apresentação em sala.

---

## Mapa Geral da Divisão do Grupo

| Integrante | Tema Principal | Etapas Cobertas | Status do Conteúdo |
|---|---|---|---|
| **Integrante 1** | Problema Não-Supervisionado, Pré-processamento e Métricas | Etapas 1 e 2 | **Etapas 1 e 2 prontas** |
| **Integrante 2** | K-Means (Escolha de $k$ e Variação Paramétrica) | Etapa 3 | **Etapa 3 pronta** |
| **Integrante 3** | K-Prototypes (Dados Mistos e Calibração de $\gamma$) | Etapa 4 | **Etapa 4 pronta** |
| **Integrante 4** | DBSCAN (Densidade, `minPts` e Gráfico *k-distance*) | Etapa 5 | **Etapa 5 pronta** |
| **Integrante 5** | Comparação Final, Perfilamento Exploratório e Árvore de Decisão | Etapas 6 e 7 | **Etapas 6 e 7 prontas** |

---

## Integrante 1 — Base, Garantia Não-Supervisionada, Normalização e Métricas

### Parte A (Etapa 1): O que você precisa saber e explicar

1. **Qual a diferença entre aprendizagem supervisionada (MP2) e não-supervisionada (MP3)?**
   - No **MP2 (supervisionado)**, nós dávamos ao modelo a "resposta certa" (`churn = 0` ou `1`) para ele aprender a prever quem ia cancelar.
   - No **MP3 (não-supervisionado / clustering)**, **removemos completamente a coluna `churn`**. O algoritmo não sabe quem cancelou ou não — o objetivo é olhar apenas para as características dos clientes e descobrir **grupos naturais** (*clusters*) de clientes parecidos entre si e diferentes dos outros grupos.
   - **Regra eliminatória do professor:** se `churn` entrar no treino/modelagem, o projeto recebe **nota zero**. Além de `churn`, também removemos `data_ocorrencia_churn` (que revelaria indiretamente quem cancelou) e colunas administrativas (`id_cliente`, datas de corte/aquisição, `partition`, `coorte`, `source_rows`, flags `imputed_*`).

2. **Qual base estamos usando e por que 4.976 clientes (e não 4.990)?**
   - Partimos do arquivo real gerado pelo grupo no **Miniprojeto 1** (`churn_imputed.csv`), que já passou por limpeza de duplicatas, tratamento de violações de domínio e imputação de valores ausentes (0 nulos nos 10 preditores).
   - Dos **4.990 clientes elegíveis**, filtramos a **coorte principal (4.976 clientes)** — os clientes com pelo menos 60 dias de histórico no corte. Os **14 clientes novos** ficam de fora porque não tiveram tempo suficiente de casa para preencher de forma justa as janelas de `chamados_60d` e `chamados_90d` (mantendo 100% de consistência com o MP1 e MP2).

3. **Quais são os 10 atributos (features) usados?**
   - **6 numéricos:** `tempo_cliente_meses`, `mensalidade_rs`, `atrasos_6m`, `chamados_30d`, `chamados_60d`, `chamados_90d`.
   - **2 categóricos:** `tipo_contrato` (`Mensal`, `Anual`, `Bienal`) e `forma_pagamento` (`Boleto`, `Cartão`, `Pix`).
   - **2 binários:** `fibra_optica` (`0`/`1`) e `debito_automatico` (`0`/`1`).

4. **Por que a normalização (padronização) é "ponto-chave" (Slide 8 da especificação)?**
   - Algoritmos como **K-Means**, **K-Prototypes** (na parte numérica) e **DBSCAN** agrupam clientes calculando a **distância Euclidiana** entre eles:
     $$d(x, y) = \sqrt{\sum_{i=1}^{n} (x_i - y_i)^2}$$
   - Se não padronizarmos as escalas, uma variável com números grandes — como `mensalidade_rs` (que varia em dezenas/centenas de reais) — gera diferenças quadráticas enormes e **esmagaria** variáveis igualmente importantes em escala pequena, como `atrasos_6m` (que varia de 0 a 6).
   - Com o **StandardScaler (Z-score)**, transformamos cada variável numérica com $z = (x - \mu) / \sigma$: todas passam a ter **média 0 e desvio-padrão 1**, contribuindo em pé de igualdade no cálculo de distância.

5. **Por que criamos múltiplas visões dos dados?**
   - **K-Means e DBSCAN** trabalham com operações numéricas/distâncias em vetores reais — por isso preparamos tanto a **visão somente numérica escalonada** (6 colunas) quanto a **visão mista codificada** (numéricas + One-Hot Encoding para categóricas + binárias = 14 colunas, em Z-score e em MinMax `[0, 1]`).
   - **K-Prototypes** foi feito justamente para **dados mistos sem One-Hot Encoding**: ele recebe as 6 numéricas padronizadas e as 4 categóricas/binárias em formato categórico nativo (índices `[6, 7, 8, 9]`), combinando distância Euclidiana + Simple Matching.
   - **Insight extra (janelas de chamados):** como `chamados_30d <= chamados_60d <= chamados_90d`, um chamado ocorrido nos últimos 30 dias aparece contado **3 vezes** na distância Euclidiana. Por isso criamos também a visão **incremental disjunta** (`chamados_30d`, `chamados_31_60d`, `chamados_61_90d`) para comparar cientificamente se remover essa contagem tripla melhora os clusters.

### Números reais da nossa base para citar na apresentação (Coorte Principal, $n = 4.976$)
- **Prova da desigualdade de escalas (ver `reports/figures/etapa1_escalas_antes_depois.png`):**
  - `mensalidade_rs`: R\$ 49,90 a R\$ 136,42 (média R\$ 83,41; DP = **18,31**).
  - `tempo_cliente_meses`: 2 a 72 meses (média 24,78; DP = **15,50**).
  - `atrasos_6m`: 0 a 5 (média 1,05; DP = **0,95**).
  - `chamados_30d`: 0 a 7 (média 0,58; DP = **0,80**).
  - *Frase pronta para a banca:* "A variância de `mensalidade_rs` é mais de **370 vezes maior** que a de `atrasos_6m`. Sem `StandardScaler`, a distância Euclidiana praticamente ignoraria atrasos e chamados de suporte."
- **Prova da multicolinearidade nos chamados (ver `reports/figures/etapa1_correlacao_chamados.png`):**
  - Correlações acumuladas: `30d` vs `60d` = **0,75**; `60d` vs `90d` = **0,83**; `30d` vs `90d` = **0,62**.
  - Nas janelas incrementais disjuntas (`0–30d`, `31–60d`, `61–90d`): correlações caem para **0,05–0,06**.
- **Perfil categórico geral:** 55,6% contrato Mensal (24,1% Anual; 20,4% Bienal); 39,7% Boleto (34,8% Cartão; 25,5% Pix); 56,8% com Fibra Óptica; 39,7% com Débito Automático.

### Perguntas prováveis do professor para o Integrante 1 (Etapa 1)
- *"Por que vocês usaram `StandardScaler` e não deixaram os dados na escala original?"* → Porque K-Means, K-Prototypes (parte numérica) e DBSCAN usam distância Euclidiana; sem padronizar, `mensalidade_rs` (DP 18,31) esmaga `atrasos_6m` (DP 0,95).
- *"Como garantiram que o modelo não usou `churn`?"* → Removemos `churn` e `data_ocorrencia_churn` na carga inicial e criamos testes automatizados (`pytest`) que quebram o pipeline caso qualquer coluna proibida reapareça.
- *"Por que deixaram os 14 clientes novos de fora?"* → Porque eles têm menos de 60 dias de casa e não tiveram tempo de exposição completa nas janelas de 60 e 90 dias de suporte.

### Parte B (Etapa 2): Como avaliamos se um clustering ficou bom (sem gabarito!)

Como removemos a coluna `churn`, **não existe "acurácia" nem "recall"**! Então como sabemos se 2, 3, 4 ou 5 grupos é o melhor número de clusters ($k$)?

#### A ideia central: Relação *Within* vs. *Between* (Slides 20–21 da aula)
Um agrupamento é bom quando obedece duas regras simultâneas:
1. **Baixo *Within* (Distância Intra-cluster pequena):** clientes dentro do **mesmo grupo** estão bem juntinhos/parecidos (boa compactação).
2. **Alto *Between* (Distância Inter-cluster grande):** grupos **diferentes** estão bem longe uns dos outros (boa separação).
- Por isso calculamos a **razão Inter / Intra**: quanto maior essa razão, mais nítidos são os grupos.

#### As 5 métricas exigidas para escolher o melhor $k$ (ver `reports/figures/etapa2_validacao_metricas_sintetico.png`)
| Métrica | O que mede (em português claro) | Melhor valor | Limitação / Cuidado |
|---|---|---|---|
| **1. Elbow (Cotovelo / SSE)** | Soma dos erros quadráticos dos clientes até o centro do seu grupo. | Onde a curva "dobra" (ganho extra começa a ficar pequeno). | Sempre cai com $k$ maior e pode ser subjetivo/sensível ao intervalo de $k$. |
| **2. Silhouette** | Para cada cliente, compara distância ao próprio grupo ($a$) vs. grupo vizinho mais próximo ($b$): $(b - a)/\max(a, b)$. Vai de $-1$ a $+1$. | **MAIOR** (mais perto de $+1$). | Valor perto de $0$ indica clientes na fronteira entre dois grupos; negativo indica grupo errado. |
| **3. Calinski-Harabasz** | Divide a separação *Between* pela dispersão *Within* (ajustada por $k$). | **MAIOR**. | Tende a favorecer clusters convexos/esféricos (como os do K-Means). |
| **4. Davies-Bouldin** | Mede o quão "misturado" cada cluster está com o seu vizinho mais parecido. | **MENOR** (mais perto de $0$). | Penaliza fortemente clusters muito espalhados ou próximos demais. |
| **5. BIC** *(ref. Mazzanti)* | Equilibra quão bem o modelo explica os dados (verossimilhança) descontando uma multa por criar clusters demais. | **MAIOR** *(na fórmula $\ln L - \frac{p}{2}\ln n$ do artigo de referência)*. | Assume aproximadamente grupos gaussianos/esféricos; sempre deixar claro que usamos a convenção "maior é melhor". |

#### Regra de decisão: Votação pela Maioria
Como nenhuma métrica sozinha é definitiva em aprendizado não-supervisionado, **as 5 métricas votam** no melhor $k$, e escolhemos o $k$ indicado pela **maioria** (em caso de empate, desempatamos pela maior Silhouette e analisamos a interpretabilidade dos grupos).

### Perguntas prováveis do professor para o Integrante 1 (Etapa 2)
- *"Por que não usamos apenas o método do Elbow?"* → Porque o Elbow é subjetivo e sensível ao intervalo de $k$ testado (como mostra o artigo *Are You Still Using the Elbow Method?*). Combinando 5 métricas complementares pela maioria, a escolha de $k$ fica muito mais robusta.
- *"O que significa Silhouette próxima de 0,2 ou 0,3 em dados reais?"* → Diferente de exemplos sintéticos perfeitos (onde Silhouette passa de 0,7), dados tabulares reais de clientes raramente têm fronteiras completamente vazias entre grupos; uma Silhouette moderada (0,2–0,4) já pode revelar segmentos de negócio úteis, desde que validados pelas distâncias Intra/Inter e pelos perfis.
- *"Por que no BIC de vocês quanto maior, melhor?"* → Porque seguimos a formulação do artigo/GitHub de referência indicado na especificação ($\text{BIC} = \ln L - \frac{p}{2}\ln n$), que tem sinal invertido em relação ao $-2\ln L + p\ln n$ clássico.

*(Bloco do Integrante 1 concluído!)*

---

## Integrante 2 — K-Means (Etapa 3)

### O que você precisa saber e explicar (do zero)

1. **Como funciona o K-Means (Slides 8–15 da aula)?**
   - Escolhe $k$ centros iniciais (**centróides**).
   - Atribui cada cliente ao centróide mais próximo pela **distância Euclidiana**.
   - Recalcula cada centróide como a **média** dos clientes que caíram naquele grupo.
   - Repete até os centróides pararem de se mover.

2. **Qual foi o resultado da votação das 5 métricas na nossa base (`etapa3_kmeans_5metricas.png`)?**
   - Testamos $k = 2 \dots 10$ nas 6 variáveis numéricas padronizadas:
     - **Silhouette** votou em **$k = 2$** (`0,2807` — muito acima de $k = 3$, que cai para `0,1905`).
     - **Calinski-Harabasz** votou em **$k = 2$** (`1.933,7`).
     - **Elbow** e **Davies-Bouldin** votaram em **$k = 5$** (`DB = 1,389`).
     - **BIC** cresceu continuamente até $k = 10$ (comportamento comum em dados reais contínuos não perfeitamente esféricos).
   - Como houve empate 2×2 entre $k=2$ e $k=5$, nosso critério transparente desempatou pela maior Silhouette → **$k = 2$**:
     - **Cluster 1:** 1.501 clientes (**30,2%**)
     - **Cluster 2:** 3.475 clientes (**69,8%**)
   - **Distâncias Intra e Inter-cluster (Euclidiana):** Intra média ao centróide = **`1,975`** | Inter entre centróides = **`2,824`** | Razão Inter/Intra par-a-par = **`1,446`** (grupos moderadamente separados ao longo do eixo PC1, que captura 42,9% da variância).

3. **Quais foram os 3 achados principais da Variação Paramétrica (`etapa3_kmeans_variacao_parametrica.png`)?**
   - **Inicialização (`random` vs `k-means++`, Slides 16–18):** rodando apenas 1 vez (`n_init = 1`), até o `k-means++` caiu em um mínimo local ruim (inércia saltou de `21.498` para `26.327`, estabilidade ARI = `0,861`). Aumentando para **`n_init = 20`**, a estabilidade sobe para **`ARI = 0,9993`** (praticamente 100% reprodutível) com convergência em apenas `6,7` iterações.
   - **O dilema das variáveis categóricas no K-Means:**
     - Quando colocamos categóricas One-Hot junto com numéricas em **Z-score** (`mixed_encoded_zscore`), o K-Means quase **ignora as categóricas** (concordância `ARI = 0,933` com o K-Means puramente numérico!).
     - Quando colocamos tudo em **MinMax `[0, 1]`**, as categóricas One-Hot dominam demais e fragmentam em $k = 10$.
     - *Gancho perfeito para passar a palavra ao Integrante 3:* "É exatamente por essa limitação do K-Means com dados mistos que o próximo algoritmo — **K-Prototypes** — é indispensável!"
   - **Janelas acumuladas vs. incrementais:** ao remover a contagem tripla de chamados (`chamados_30d/31_60d/61_90d`), a Silhouette cai para `0,176` (em $k=7$), revelando que a divisão $k=2$ do K-Means padrão é fortemente guiada pela intensidade de contato com o suporte.

### Perguntas prováveis do professor para o Integrante 2
- *"Por que vocês escolheram $k=2$ se Elbow e Davies-Bouldin apontaram $k=5$?"* → Mostramos o empate transparente 2×2 e que a Silhouette cai quase um terço de $k=2$ (`0,281`) para $k=3..5$ (`0,190`), mas também registramos os resultados de todos os $k$ para comparação.
- *"Por que `n_init = 20` importa?"* → Provamos experimentalmente em 15 sementes que `n_init = 1` pode cair em mínimo local (inércia +22% pior), enquanto `n_init = 20` com `k-means++` garante estabilidade de `0,9993`.

## Integrante 3 — K-Prototypes (Etapa 4)

### O que você precisa saber e explicar (do zero)

1. **Por que o K-Prototypes existe (Slides 30–37 da aula)?**
   - O **K-Means** só sabe calcular média e distância Euclidiana (feito para **números**).
   - O **K-Modes** usa a **moda** (categoria mais frequente) e **Simple Matching** (conta quantas categorias são diferentes: `0` se igual, `1` se diferente) — feito para **textos/categorias**.
   - O **K-Prototypes** junta os dois na mesma fórmula para **dados mistos** (como nossa base de churn!):
     $$d(x, y) = d_1(x_{\text{num}}, y_{\text{num}}) + \gamma \, d_2(x_{\text{cat}}, y_{\text{cat}})$$
   - O parâmetro **`gamma` ($\gamma$)** é o "botão de volume" entre variáveis numéricas e categóricas:
     - $\gamma$ muito pequeno → algoritmo quase ignora categóricas (vira quase um K-Means).
     - $\gamma$ muito grande → algoritmo quase ignora numéricas (vira quase um K-Modes).

2. **Escolha de $k$ pelas 5 métricas (`etapa4_kprototypes_5metricas.png`)**
   - Na base mista nativa (6 numéricas padronizadas + 4 categóricas: `tipo_contrato`, `forma_pagamento`, `fibra_optica`, `debito_automatico`), a votação das 5 métricas deu **maioria direta em $k = 5$** (votos de **Elbow** e **Davies-Bouldin**; Silhouette Gower votou em 3, CH em 2 e BIC em 10).

3. **O achado espetacular da variação de `gamma` (`etapa4_kprototypes_variacao_gamma.png`)**
   - Variamos $\gamma$ de `0,10` até `3,00` (passando por `0,50` padrão da biblioteca e `1,00` heurística do Slide 35 = média dos desvios-padrão):
     - A separação numérica ($R^2$) caiu de `0,499` → `0,351`.
     - A separação categórica (V de Cramér médio) subiu de `0,232` → `0,556`.
     - **As duas curvas se cruzam exatamente em $\gamma = 1,50$** (`R² = 0,431` e `V de Cramér = 0,432`)!
   - Esse ponto de equilíbrio gerou **5 clusters muito bem balanceados** (`23,9%`, `19,1%`, `25,5%`, `15,4%`, `16,0%`), elevando a **Razão Inter/Intra Gower para `1,448`** (contra apenas `1,135` do K-Means!) e separando fortemente **Fibra Óptica (`V = 0,909`)**, **Débito Automático (`V = 0,348`)** e **Tipo de Contrato (`V = 0,261`)**!

4. **Sensibilidade à inicialização (`Cao` vs `Huang`)**
   - Em 5 sementes com `n_init = 1`, `Huang` atingiu maior estabilidade (`ARI = 0,722` em `gamma=0,5`) que `Cao` (`0,545`), mostrando que múltiplas reinicializações (`n_init >= 5`) são indispensáveis também no K-Prototypes.

### Perguntas prováveis do professor para o Integrante 3
- *"Por que vocês não deixaram `gamma` no padrão `0,5`?"* → Porque no padrão `0,5` o V de Cramér categórico ainda era baixo (`0,248`) e a separação numérica dominava (`0,497`). Subir para `1,5` atingiu o ponto exato de equilíbrio (`0,431` vs `0,432`) e aumentou a Silhouette Gower em +31% (`0,087 → 0,114`).
- *"Por que `fibra_optica` e `debito_automatico` entraram como categóricas no K-Prototypes?"* → Porque são atributos binários qualitativos ("Sim"/"Não"); tratá-los via Simple Matching/Moda evita médias sem sentido físico como "0,63 fibra óptica".

## Integrante 4 — DBSCAN (Etapa 5)

### O que você precisa saber e explicar (do zero)

1. **O que muda do K-Means/K-Prototypes para o DBSCAN (Slides 38–43 da aula)?**
   - No K-Means e K-Prototypes você **obriga** o algoritmo a criar exatamente $k$ grupos e **todo cliente** tem que entrar em algum grupo (mesmo pontos muito estranhos/outliers).
   - No **DBSCAN** (*Density-Based Spatial Clustering of Applications with Noise*), você **não escolhe $k$**! Você escolhe apenas:
     - **`eps` ($\varepsilon$):** o raio da vizinhança ao redor de cada ponto.
     - **`minPts` (`min_samples`):** quantos vizinhos precisa ter dentro do raio $\varepsilon$ para aquela região ser considerada **densa**.
   - Ele classifica cada cliente em **3 tipos** (Slide 42):
     - **Core point (núcleo):** tem pelo menos `minPts` clientes no raio $\varepsilon$.
     - **Border point (fronteira):** está dentro do raio de um *core point*, mas não tem vizinhos suficientes sozinho.
     - **Noise point (ruído = `-1`):** está isolado em região vazia — é um **outlier natural**!

2. **Como calibramos `minPts` e `eps` usando as técnicas da aula (`etapa5_dbscan_kdistance.png`)?**
   - **Heurística de `minPts` (Slides 44–47):** começamos em $D+1$ e $2 \cdot D$ (no 6D numérico: 7 e 12; no 10D Gower: 11 e 20) e testamos valores mais altos (20, 30, 50, 80) adequados a ~5.000 registros.
   - **Gráfico *k-distance* (Slides 48–49):** plotamos a distância de cada cliente ao seu $k$-ésimo vizinho mais próximo em ordem crescente. Onde a curva sobe bruscamente ("cotovelo"), temos a transição de regiões densas para regiões ruidosas:
     - No **6D Numérico**: cotovelos entre `eps ≈ 1,22` (`minPts=7`) e `1,79` (`minPts=50`).
     - No **10D Misto (Gower)**: cotovelos entre `eps ≈ 0,072` (`minPts=11`) e `0,146` (`minPts=80`).

3. **Os dois achados mais impressionantes da nossa Grade Paramétrica (`etapa5_dbscan_grid_heatmap_*.png`)**
   - **DBSCAN Numérico 6D (`eps = 1,20, min_samples = 20`):**
     - Exatamente na borda do cotovelo do *k-distance*, o DBSCAN encontra **3 clusters naturais** (`56,0%`, `29,0%` e `8,0%`) + **348 clientes de ruído (`7,0%`)**, com `Silhouette = 0,146`, `CH = 804,5` e `Razão Inter/Intra = 1,292`.
     - Se aumentarmos `eps` só um pouquinho (`1,20 → 1,35`), tudo se funde em **1 único cluster gigante** — mostrando a altíssima sensibilidade do DBSCAN a $\varepsilon$ em dados tabulares!
   - **DBSCAN Misto 10D (Distância de Gower):**
     - **Curiosidade matemática de ouro para impressionar a banca:** na distância de Gower com 10 variáveis, mudar 1 variável categórica soma exatos **`0,10`** na distância. Por isso, para `eps <= 0,10` o DBSCAN separa exatamente os estratos categóricos puros (com `eps = 0,06, minPts = 50`, acha **18 estratos densos** com **`Silhouette Gower = 0,5365`** e **`Razão Inter/Intra = 3,57`**!, marcando 36,0% de casos raros como ruído). Mas assim que `eps` passa de `0,10` para **`0,12`**, todos os 36 estratos se ligam em cadeia (*connectivity*) e viram **1 único cluster**!

### Perguntas prováveis do professor para o Integrante 4
- *"Qual a maior força e a maior limitação do DBSCAN nesta base de churn?"* → **Força:** descobre automaticamente **outliers reais (`-1`)** (os 7% de clientes extremos em suporte/atrasos no 6D) sem ser distorcido por eles. **Limitação:** em bases tabulares de 6–10 dimensões com densidade contínua, é extremamente sensível a pequenas variações de `eps` (passando abruptamente de muitos micro-clusters/muito ruído para 1 único cluster gigante).
- *"Como vocês escolheram o `eps`?"* → Não chutamos! Usamos o gráfico de distância $k$ (*k-distance plot*) ensinado nos Slides 48–49 para mapear o cotovelo e varremos sistematicamente a grade `(eps × min_samples)`.

## Integrante 5 — Comparação Final, Perfilamento Exploratório e Árvore de Decisão (Etapas 6 e 7)

### O que você precisa saber e explicar (do zero)

1. **Como comparar 3 algoritmos tão diferentes de forma justa (`etapa6_comparacao_algoritmos.png`)?**
   - Colocamos todos na **mesma régua mista (Distância de Gower nas 10 variáveis)** e medimos o quanto cada um separa variáveis **numéricas ($R^2$)** vs **categóricas (V de Cramér)**:
     - **K-Means ($k=2$):** separa bem suporte numérico (`R² = 0,280`), mas quase ignora categóricas (`V = 0,063`).
     - **K-Prototypes ($k=5, \gamma=1,5$):** **melhor equilíbrio global para segmentação de clientes** (`R² = 0,431` e `V = 0,432`, Razão Inter/Intra Gower = `1,448`, 5 grupos balanceados sem descartar nenhum cliente).
     - **DBSCAN:** tem dois papéis complementares — em **Gower** isola os 18 estratos categóricos puros (`Silhouette = 0,537`, `V = 1,000`, com 36% de ruído); no **6D Numérico** funciona como **detector automático de outliers operacionais** (7%–10% de clientes extremos).

2. **Os 5 perfis reais descobertos pelo K-Prototypes (`etapa6_boxplots_kprototypes.png` e `etapa6_heatmap_perfis_kprototypes.png`)**
   - **Cluster 1 (23,9%) — Fibra Veterano Mensal com Atraso:** 98,3% Fibra, R\$ 97,25, 30,7 meses, 74,7% Mensal, maior média de atrasos (`1,50`), baixo suporte.
   - **Cluster 2 (19,1%) — Fibra Fidelizado / Protegido:** 92,5% Fibra, R\$ 95,26, 77,6% Anual/Bienal, 72,4% Débito Automático, menor média de atrasos (`0,43`, mediana `0`).
   - **Cluster 3 (25,5%) — Plano Básico Tranquilo:** 98,3% sem Fibra, R\$ 65,21, 28,1 meses, quase zero chamados (`0,63` em 90d).
   - **Cluster 4 (15,4%) — Plano Básico Recente com Atrito:** 95,3% sem Fibra, R\$ 65,45, mais recente (`18,8` meses), suporte alto para plano básico (`2,24` em 90d).
   - **Cluster 5 (16,0%) — Fibra Recente em Crise de Suporte:** 90,1% Fibra, R\$ 94,93, recente (`19,1` meses), **explosão de chamados (`3,80` em 90d, mediana 4!)**.

3. **Por que usar uma Árvore de Decisão se o projeto é não-supervisionado (Slide 8 da especificação)?**
   - **Atenção máxima:** Nós **NÃO** estamos prevendo `churn`! Estamos usando os **próprios clusters encontrados** (`Cluster 1`..`Cluster 5`) como alvo da árvore — técnica conhecida como *surrogate model* (modelo explicador).
   - Cada caminho da raiz até uma folha gera uma **regra `SE-ENTÃO`** fácil de ler em português!
   - **Importância da poda (`etapa7_poda_fidelidade_vs_folhas.png`, Slides 40–48 da aula de Árvores):**
     - Sem poda, a árvore do K-Prototypes gerou **475 folhas** (impossível de apresentar!). Combinando pré-poda (`max_depth`, `min_samples_leaf=30`) + pós-poda (`ccp_alpha`), reduzimos para **10 folhas** mantendo **78,5% de fidelidade** e purezas de **81% a 96%** nas regras principais!
     - No K-Means, apenas **5 folhas** (`depth=3`) alcançam **97,4% de fidelidade** — provando que 100% da divisão do K-Means vem apenas das janelas de chamados (`etapa7_importancia_variaveis.png`)!
     - Nos outliers do DBSCAN 6D, apenas **5 folhas** isolam com **100% de pureza** os clientes em crise aguda de suporte (`3+` chamados em 30d) ou inadimplência crônica (`4+` atrasos em 6m)!

### Perguntas prováveis do professor para o Integrante 5
- *"Qual dos 3 algoritmos vocês escolheriam na prática para esta operadora e por quê?"* → **K-Prototypes ($k=5, \gamma=1,5$)** como segmentação principal (pois combina produto, contrato, pagamento e comportamento de suporte/atraso sem perder clientes), **complementado pelo DBSCAN 6D** como radar de alertas/outliers críticos (os 7%–10% extremos).
- *"Usar Árvore de Decisão no final não transforma o problema em supervisionado?"* → Não! O agrupamento inteiro foi descoberto sem `churn`. A árvore entra apenas depois, como ferramenta de interpretabilidade para traduzir os grupos descobertos em regras de negócio `SE-ENTÃO` (exatamente como orienta o Slide 8).
