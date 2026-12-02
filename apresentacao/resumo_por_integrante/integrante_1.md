# Roteiro Individual — Integrante 1

**Tema:** Problema Não-Supervisionado, Base do MP1, Pré-processamento e Metodologia de Avaliação  
**Slides sugeridos no Guia:** **Slides 1 a 6** (ver `../GUIA_APRESENTACAO.md`) | **Tempo:** ~3–4 minutos  
**Seções no Notebook:** Seções 1 e 2

---

## 1. Seus Gráficos e Tabelas Prontos
- `../graficos/01_etapa1_escalas_antes_depois.png` *(Slide 3)*
- `../graficos/02_etapa1_correlacao_chamados.png` *(Slide 4)*
- `../graficos/03_etapa2_validacao_metricas_sintetico.png` *(Slide 6)*
- `../tabelas/01_estatisticas_numericas_etapa1.csv`, `02_distribuicao_categoricas_etapa1.csv`, `03_validacao_sintetica_5metricas.csv`

## 2. O que você precisa dominar (explicado do zero)
1. **Supervisionado (MP2) vs. Não-Supervisionado (MP3):** No MP3 **tiramos o gabarito (`churn`)**. O objetivo não é prever cancelamento, mas descobrir **grupos naturais** (*clusters*) olhando apenas o perfil do cliente. Remover `churn` e `data_ocorrencia_churn` é obrigatório sob pena de nota zero — e temos testes automatizados (`pytest`) garantindo isso.
2. **Base e Coorte (4.976 clientes, 10 preditores, 0 nulos):** Partimos do `churn_imputed.csv` do MP1 (4.990 elegíveis) e filtramos a **coorte principal (4.976)**, removendo os 14 clientes novos (< 60 dias de casa, sem exposição completa nas janelas de `chamados_60d`/`90d`) e as 23 colunas proibidas/administrativas (IDs, constantes, `tempo_cliente_dias` com corr = 1,000, `partition`, `status_suporte` e flags `imputed_*`).
3. **Por que normalizar (`StandardScaler`)?** Algoritmos baseados em distância usam distância Euclidiana. Na nossa base, `mensalidade_rs` (DP = `18,31`) tem variância **> 370× maior** que `atrasos_6m` (DP = `0,95`) e **> 520× maior** que `chamados_30d` (DP = `0,80`). Sem padronizar (média 0, DP 1), mensalidade e tempo de casa esmagariam atrasos e suporte.
4. **Multicolinearidade nos chamados e visões de dados:** `chamados_30d <= 60d <= 90d` têm correlações de `0,75` e `0,83` (um chamado recente conta 3×). Criamos também a visão incremental disjunta (`0–30d`, `31–60d`, `61–90d`, correlação `0,05–0,06`) e preparamos visões específicas para cada algoritmo (numérica, mista OHE e mista nativa + distância de Gower).
5. **Como avaliar sem gabarito:**
   - **Within vs. Between (Slides 20–21):** queremos **baixa distância Intra-cluster** (grupos compactos) e **alta distância Inter-cluster** (grupos afastados) → alta razão Inter/Intra.
   - **5 métricas por votação da maioria (Slide 7):** **Elbow** (joelho geométrico), **Silhouette** (MAIOR), **Calinski-Harabasz** (MAIOR), **Davies-Bouldin** (MENOR) e **BIC** (convenção Mazzanti $\ln L - \frac{p}{2}\ln n$: MAIOR). Validamos o módulo em uma base sintética com 4 grupos reais e todas as **5/5 acertaram $k = 4$**!

## 3. Perguntas Prováveis da Banca (com resposta pronta)
- *"Por que removeram as 10 flags `imputed_*`?"* → Porque em clustering por distância elas criariam grupos artificiais de "clientes cujo cadastro veio faltando no sistema" em vez de agrupar por comportamento real.
- *"Por que no BIC de vocês maior é melhor?"* → Seguimos exatamente a formulação do artigo/GitHub citado no Slide 7 (*Are You Still Using the Elbow Method?*, Samuele Mazzanti), onde $\text{BIC} = \ln L - \frac{p}{2}\ln n$.

## 4. Transição para o Integrante 2
*"Com os 4.976 clientes limpos sem `churn`, padronizados e nossas 5 réguas de avaliação validadas, passo para o Integrante 2 apresentar o primeiro algoritmo: o K-Means."*
