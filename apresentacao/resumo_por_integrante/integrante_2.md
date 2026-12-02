# Roteiro Individual — Integrante 2

**Tema:** Algoritmo 1 — K-Means (Escolha de $k$ e Variação Paramétrica)  
**Slides sugeridos no Guia:** **Slides 7 a 11** (ver `../GUIA_APRESENTACAO.md`) | **Tempo:** ~3–4 minutos  
**Seção no Notebook:** Seção 3

---

## 1. Seus Gráficos e Tabelas Prontos
- `../graficos/04_etapa3_kmeans_5metricas.png` *(Slide 7)*
- `../graficos/05_etapa3_kmeans_variacao_parametrica.png` *(Slides 8 e 9)*
- `../graficos/06_etapa3_kmeans_pca_clusters.png` *(Slide 10)*
- `../tabelas/04_kmeans_metricas_numericas.csv`, `05_kmeans_sensibilidade_inicializacao.csv`

## 2. O que você precisa dominar (explicado do zero)
1. **Como funciona o K-Means (Slides 8–15):** Fixa $k$ centróides iniciais, atribui cada cliente ao centróide mais próximo (distância Euclidiana), recalcula cada centróide pela média do grupo e repete até convergir.
2. **Escolha de $k$ pelas 5 métricas (`numeric_scaled`, $k = 2 \dots 10$):**
   - **Silhouette (`0,2807`)** e **Calinski-Harabasz (`1.933,7`)** votaram em **$k = 2$** (a Silhouette despenca para `0,1905` em $k=3$).
   - **Elbow** e **Davies-Bouldin (`1,389`)** votaram em **$k = 5$**; **BIC** cresceu até $k = 10$.
   - Empate 2×2 entre $k=2$ e $k=5$ → desempate transparente pela maior Silhouette → **$k = 2$**.
3. **Variação Paramétrica 1 — Inicialização (Slides 16–18):** Em 15 sementes com `n_init = 1`, até `k-means++` caiu em mínimo local ruim (inércia saltou de `21.498` para `26.327`, `ARI = 0,861`). Com **`k-means++` e `n_init = 20`**, a estabilidade chega a **`ARI = 0,9993`** com convergência em apenas `6,67` iterações!
4. **Variação Paramétrica 2 — Representações dos Dados:**
   - **Mista OHE + Z-score (14 cols):** `ARI = 0,933` com o K-Means puramente numérico! As dummies `{0,1}` (variância $\le 0,25$) quase não pesam frente às numéricas Z-score (variância `1,0`) → K-Means praticamente **ignora as categóricas** (`V de Cramér = 0,063–0,074`).
   - **Mista OHE + MinMax `[0,1]`:** extremo oposto — numéricas perdem peso e dummies dominam, empurrando para $k = 10$.
   - **Chamados Incrementais (sem contagem tripla):** Silhouette cai para `0,176` (em $k=7$, `ARI = 0,105`), provando que a divisão $k=2$ do K-Means padrão separa basicamente **alto suporte** (Cluster 1: `30,2%`, 1.501 cli) vs **baixo suporte** (Cluster 2: `69,8%`, 3.475 cli).
5. **Distâncias Intra/Inter-cluster ($k=2$):** Intra centróide = `1,975` | Inter centróides = `2,824` | Razão par-a-par Euclidiana = `1,446`. Porém, na métrica mista Gower (10 variáveis), a razão cai para apenas **`1,135`** (Silhouette Gower = `0,112`).

## 3. Perguntas Prováveis da Banca (com resposta pronta)
- *"Por que não ficaram com $k = 5$ se Elbow e Davies-Bouldin votaram em 5?"* → Houve empate 2×2; nosso critério pré-definido desempata pela Silhouette, que cai quase 32% de $k=2$ (`0,281`) para $k=3..5$ (`0,190`).
- *"Por que o K-Means com One-Hot não resolveu os dados mistos?"* → Provamos o dilema de escala: em Z-score as dummies somem (`ARI = 0,933` com o numérico); em MinMax elas esmagam as numéricas.

## 4. Transição para o Integrante 3
*"Como o K-Means não consegue equilibrar variáveis numéricas e categóricas de forma nativa, passo para o Integrante 3 mostrar como o K-Prototypes resolve exatamente esse problema."*
