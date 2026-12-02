# Roteiro Individual — Integrante 3

**Tema:** Algoritmo 2 — K-Prototypes (Dados Mistos Nativos e Calibração de $\gamma$)  
**Slides sugeridos no Guia:** **Slides 12 a 16** (ver `../GUIA_APRESENTACAO.md`) | **Tempo:** ~3–4 minutos  
**Seção no Notebook:** Seção 4

---

## 1. Seus Gráficos e Tabelas Prontos
- `../graficos/07_etapa4_kprototypes_5metricas.png` *(Slide 13)*
- `../graficos/08_etapa4_kprototypes_variacao_gamma.png` *(Slides 14 e 15)*
- `../graficos/09_etapa4_kprototypes_pca_clusters.png` *(Slide 16)*
- `../tabelas/06_kprototypes_metricas_padrao.csv`, `07_kprototypes_variacao_gamma.csv`, `08_kprototypes_inicializacao_cao_huang.csv`

## 2. O que você precisa dominar (explicado do zero)
1. **Como funciona o K-Prototypes (Slides 30–37):** Junta o **K-Means** (distância Euclidiana + média nas 6 numéricas) com o **K-Modes** (*Simple Matching* + **moda** nas 4 categóricas: `tipo_contrato`, `forma_pagamento`, `fibra_optica` Sim/Não, `debito_automatico` Sim/Não):
   $$d(x, y) = d_1(x_{\text{num}}, y_{\text{num}}) + \gamma \, d_2(x_{\text{cat}}, y_{\text{cat}})$$
2. **Escolha de $k$ pelas 5 métricas:** Votação direta (sem empate) em **$k = 5$** (votos de **Elbow** no custo misto e **Davies-Bouldin** = `1,711`; Silhouette Gower votou em 3, CH em 2 e BIC em 10). Ao considerar as variáveis categóricas, a base se revela muito mais rica do que os 2 grupos do K-Means!
3. **Estudo Paramétrico de $\gamma$ (`gamma`) — Seu grande destaque!:**
   - Variamos $\gamma$ em 8 pontos de `0,10` até `3,00` (incluindo `0,50` padrão da biblioteca `kmodes` e `1,00` heurística do Slide 35 = média dos desvios-padrão).
   - Comprovamos a teoria de **Huang (1997)** e dos **Slides 35–36**: conforme $\gamma$ sobe, a separação numérica ($R^2$) cai monotonicamente (`0,499 → 0,351`) e a associação categórica (V de Cramér) sobe monotonicamente (`0,232 → 0,556`).
   - **As duas curvas se cruzam exatamente em $\gamma = 1,50$:** equilíbrio quase exato (`R² = 0,431` e `V de Cramér = 0,432`)!
4. **Inicialização (`Cao` vs. `Huang`):** Em 5 sementes (`n_init=1`), `Huang` (`gamma=0,5`) teve maior estabilidade (`ARI = 0,722`) que `Cao` (`0,545`); ambos mostram variação entre sementes, justificando múltiplas reinicializações (`n_init = 5`) no modelo final.
5. **Qualidade e Equilíbrio dos 5 Clusters ($k=5, \gamma=1,50$):**
   - **Tamanhos super balanceados:** `23,9%`, `19,1%`, `25,5%`, `15,4%` e `16,0%`.
   - **Distâncias Gower:** Intra = `0,2437`, Inter = `0,3529`, **Razão Inter/Intra = `1,448`** (muito superior ao K-Means, `1,135`!).
   - **Força categórica por variável (V de Cramér):** `fibra_optica = 0,909`, `debito_automatico = 0,348`, `tipo_contrato = 0,261`, `forma_pagamento = 0,212`.

## 3. Perguntas Prováveis da Banca (com resposta pronta)
- *"Por que vocês escolheram `gamma = 1,5` e não o `gamma = 0,5` padrão ou `1,0` da heurística?"* → Em `0,5` as categóricas ainda estavam subaproveitadas (`V = 0,248`); em `1,5` encontramos o cruzamento exato entre separação numérica (`0,431`) e categórica (`0,432`), ganhando +31% de Silhouette Gower (`0,087 → 0,114`) sem destruir a estrutura numérica.
- *"Por que `fibra_optica` e `debito_automatico` entraram como categóricas?"* → Porque são indicadores qualitativos Sim/Não; tratá-los por Simple Matching e Moda evita centróides sem significado físico.

## 4. Transição para o Integrante 4
*"Tanto K-Means quanto K-Prototypes forçam 100% dos clientes a entrar em algum cluster. Agora o Integrante 4 apresenta o DBSCAN, que agrupa por densidade e consegue isolar automaticamente clientes atípicos como ruído."*
