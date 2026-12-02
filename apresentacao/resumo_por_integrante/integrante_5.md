# Roteiro Individual — Integrante 5

**Tema:** Comparação Final dos 3 Algoritmos, Perfilamento Exploratório e Regras via Árvore de Decisão  
**Slides sugeridos no Guia:** **Slides 21 a 26** (ver `../GUIA_APRESENTACAO.md`) | **Tempo:** ~4–5 minutos  
**Seções no Notebook:** Seções 6, 7, 8 e 9

---

## 1. Seus Gráficos e Tabelas Prontos
- `../graficos/14_etapa6_comparacao_algoritmos.png` *(Slide 21)*
- `../graficos/15_etapa6_boxplots_kprototypes.png` *(Slide 22)* + `17_etapa6_boxplots_kmeans.png` *(apoio)*
- `../graficos/16_etapa6_heatmap_perfis_kprototypes.png` e `18_etapa6_dbscan_ruido_vs_denso.png` *(Slide 23)*
- `../graficos/19_etapa7_poda_fidelidade_vs_folhas.png` e `22_etapa7_importancia_variaveis.png` *(Slide 24)*
- `../graficos/20_etapa7_arvore_kprototypes.png` *(Slide 25)* + `21_etapa7_arvore_kmeans.png` *(apoio)*
- `../tabelas/11_` a `18_`

## 2. O que você precisa dominar (explicado do zero)
1. **Comparação justa na régua comum (Slide 21):**
   - **K-Means ($k=2$):** separa suporte (`R² = 0,280`), mas quase ignora categóricas (`V = 0,063`).
   - **K-Prototypes ($k=5, \gamma=1,5$):** **melhor equilíbrio global** (`R² = 0,431`, `V = 0,432`, Razão Inter/Intra Gower = `1,448`, 0% ruído, 5 grupos balanceados).
   - **DBSCAN:** em Gower isola 18 estratos categóricos puros (`Sil = 0,536`, `V = 1,000`, mas 36% ruído); em 6D é ótimo **detector de outliers** (7%–10% de casos críticos).
2. **Os 5 perfis reais descobertos pelo K-Prototypes (Slides 22–23 — Box Plots + Heatmap):**
   - **C1 (23,9%) — Fibra Veterano Mensal com Atraso:** 98,3% Fibra, R\$ 97,25, 30,7m, 74,7% Mensal, 51,2% Boleto, **maior atraso (`1,50`)**, baixo suporte.
   - **C2 (19,1%) — Fibra Fidelizado / Protegido:** 92,5% Fibra, R\$ 95,26, **77,6% Anual/Bienal**, **72,4% Débito Auto**, **menor atraso (`0,43`, mediana `0`)**.
   - **C3 (25,5%) — Plano Básico Tranquilo:** 98,3% sem Fibra, R\$ 65,21, 28,1m, **menor suporte (`0,63`/90d)**.
   - **C4 (15,4%) — Plano Básico Recente com Atrito:** 95,3% sem Fibra, R\$ 65,45, mais recente (`18,8m`), suporte elevado (`2,24`/90d).
   - **C5 (16,0%) — Fibra Recente em Crise de Suporte:** 90,1% Fibra, R\$ 94,93, recente (`19,1m`), **explosão de chamados (`3,80`/90d, mediana 4)**.
3. **Árvore de Decisão como Explicadora + Poda (Slides 24–25):**
   - **Jamais usamos `churn`!** O alvo da árvore são os **rótulos dos clusters** (`Cluster 1..5`).
   - Combinando **pré-poda (`max_depth`, `min_samples_leaf=30`) + pós-poda (`ccp_alpha`)** (Slide 48 da aula de Árvores):
     - **K-Means:** `55 → 5 folhas` (`CV = 97,4%`) — 100% da importância Gini nos chamados!
     - **K-Prototypes:** `475 → 10 folhas` (`CV = 78,5%`) — combina `fibra_optica` (37,7%), `chamados` (51,7%), `tipo_contrato_Mensal` (8,1%) e `debito_automatico` (2,6%), gerando regras `SE-ENTÃO` com **pureza de 76% a 95,6%**!
     - **DBSCAN Outliers 6D:** apenas `5 folhas` identificam com **100% de pureza** clientes com `3+` chamados/30d (`R03`) ou `4+` atrasos/6m (`R05`)!
4. **Recomendação Final (Slide 26):** Usar **K-Prototypes ($k=5, \gamma=1,5$)** como segmentação comercial principal + **DBSCAN 6D** como radar contínuo de outliers operacionais, com ações práticas específicas para cada persona.

## 3. Perguntas Prováveis da Banca (com resposta pronta)
- *"Usar Árvore de Decisão não torna o projeto supervisionado?"* → Não! Todo o clustering foi 100% não-supervisionado (sem `churn`). A árvore entra apenas como modelo *surrogate* (explicador) para traduzir os clusters em regras `SE-ENTÃO` legíveis, conforme o Slide 8 da especificação.
- *"Por que a fidelidade da árvore do K-Prototypes ficou em 78,5% e não 98% como no K-Means?"* → Porque o K-Means dividiu os dados em 2 grupos quase que só em uma variável (`chamados`), fácil de cortar com 3 regras; já o K-Prototypes combina 10 variáveis mistas em 5 fronteiras diagonais — podar de 475 para 10 folhas troca ~10 pontos de fidelidade bruta por regras limpas e interpretáveis (Navalha de Occam, Slide 38), mantendo pureza de 81%–96% nos perfis principais!
