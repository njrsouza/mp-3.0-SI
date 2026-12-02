# Roteiro Individual — Integrante 4

**Tema:** Algoritmo 3 — DBSCAN (Densidade, `minPts`, Gráfico *k-distance* e Variação de `eps`)  
**Slides sugeridos no Guia:** **Slides 17 a 20** (ver `../GUIA_APRESENTACAO.md`) | **Tempo:** ~3–4 minutos  
**Seção no Notebook:** Seção 5

---

## 1. Seus Gráficos e Tabelas Prontos
- `../graficos/10_etapa5_dbscan_kdistance.png` *(Slide 17)*
- `../graficos/11_etapa5_dbscan_grid_heatmap_numerico.png` *(Slide 18)*
- `../graficos/12_etapa5_dbscan_grid_heatmap_gower.png` *(Slide 19)*
- `../graficos/13_etapa5_dbscan_clusters_ruido.png` *(Slide 20)*
- `../tabelas/09_dbscan_grade_numerica.csv`, `10_dbscan_grade_mista_gower.csv`

## 2. O que você precisa dominar (explicado do zero)
1. **Como funciona o DBSCAN (Slides 38–43):** Não escolhemos $k$ antes! Definimos apenas o raio **`eps` ($\varepsilon$)** e o mínimo de vizinhos **`minPts` (`min_samples`)**. Cada ponto vira **Core** (região densa), **Border** (borda de região densa) ou **Noise (`-1`)** (ponto isolado / **outlier**). Clusters crescem por *reachability* e *connectivity* (encadeamento transitivo).
2. **Calibração científica com heurísticas + Gráfico *k-distance* (Slides 44–49):**
   - `minPts` a partir de $D+1$ e $2 \cdot D$ (6D numérico: `7, 12, 20, 30, 50`; 10D Gower: `11, 20, 30, 50, 80`).
   - Cotovelos detectados nos gráficos *k-distance*: `eps ≈ 1,22–1,79` (6D numérico) e `eps ≈ 0,072–0,146` (10D Gower).
3. **Resultado no DBSCAN Numérico 6D (`eps = 1,20, min_samples = 20`):**
   - Encontra **3 clusters naturais** (`56,0%`, `29,0%` e `8,0%`) + **348 clientes de ruído/outliers (`7,0%`)**, com `Silhouette = 0,146`, `CH = 804,5` e `Razão Inter/Intra = 1,292`.
   - **Sensibilidade extrema a $\varepsilon$:** ao passar de `eps = 1,20` para `1,35` (exatamente na região do cotovelo), os 3 clusters colapsam em **1 único cluster gigante** (93%–99% dos clientes)!
4. **Resultado brilhante no DBSCAN Misto 10D (Distância de Gower):**
   - Com 10 atributos na distância de Gower, divergir em **1 atributo categórico** soma exatos **`0,10`**.
   - Por isso, para `eps <= 0,10`, o DBSCAN separa apenas clientes com **combinação categórica idêntica** ($3 \times 3 \times 2 \times 2 = 36$ combinações): em `eps = 0,06, minPts = 50`, isola os **18 estratos mais densos** com **`Silhouette Gower = 0,5365`**, **`Razão Inter/Intra = 3,572`** e **`V de Cramér = 1,000`** (com 36,0% de ruído).
   - Assim que `eps` cruza **`0,12`** ($> 0,10$), a conectividade transitiva liga estratos vizinhos e **tudo colapsa em 1 único cluster**!
5. **Papel prático do DBSCAN na nossa base:** Excelente **detector automático de outliers operacionais** (7%–10% extremos no 6D), mas difícil de usar sozinho para segmentação executiva de 100% da base pela alta sensibilidade a `eps`.

## 3. Perguntas Prováveis da Banca (com resposta pronta)
- *"Por que no heatmap do Gower pula de 31–36 clusters em `eps=0,10` direto para 1 cluster em `eps=0,12`?"* → Porque cada coluna categórica diferente adiciona exatamente `1/10 = 0,10` na distância de Gower. Acima de `0,10`, clientes que diferem em 1 categoria passam a ficar dentro do raio $\varepsilon$ e conectam todos os estratos por transitividade!
- *"Ter 7% de ruído no DBSCAN 6D é ruim?"* → Pelo contrário: como o Integrante 5 vai mostrar, esses pontos `-1` são clientes em situação extrema de suporte (3+ chamados no mês) ou inadimplência (4+ atrasos), ou seja, alertas reais de negócio!

## 4. Transição para o Integrante 5
*"Agora que conhecemos K-Means, K-Prototypes e DBSCAN individualmente, o Integrante 5 vai colocá-los lado a lado na mesma régua, abrir o perfil detalhado de cada grupo e extrair regras `SE-ENTÃO` com Árvore de Decisão."*
