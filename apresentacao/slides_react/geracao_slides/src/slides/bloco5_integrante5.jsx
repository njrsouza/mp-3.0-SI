import React from 'react';
import { Figura, SlideBase } from '../componentes/SlideBase.jsx';

export function slidesIntegrante5(isVisible) {
  return [
    /* ---------- SLIDE 21: COMPARAÇÃO CONSOLIDADA ---------- */
    <SlideBase
      key={21}
      numero={21}
      integrante={5}
      kicker="6. Comparação Final dos 3 Algoritmos"
      titulo="K-Means vs. K-Prototypes vs. DBSCAN na Mesma Régua Comum"
      subtitulo="Avaliação unificada via Distância de Gower (10 variáveis), R² numérico, V de Cramér e ARI"
      visivel={isVisible(21)}
    >
      <div className="cols-2-chart">
        <Figura
          src="14_etapa6_comparacao_algoritmos.png"
          alt="Comparação consolidada dos 3 algoritmos"
          legenda="1. Silhouette Gower | 2. Razão Between/Within | 3. Equilíbrio R² Numérico vs. V Cramér | 4. Concordância ARI."
        />
        <div className="pilha">
          <div className="card soft">
            <h3>Quadro Comparativo (n = 4.976)</h3>
            <table className="tabela compacta">
              <thead>
                <tr>
                  <th>Modelo</th>
                  <th className="num">k</th>
                  <th className="num">Ruído</th>
                  <th className="num">Sil. G</th>
                  <th className="num">R² / V</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>KM Num</td>
                  <td className="num">2</td>
                  <td className="num">0%</td>
                  <td className="num">0,112</td>
                  <td className="num">0,28 / 0,06</td>
                </tr>
                <tr>
                  <td>KM Misto</td>
                  <td className="num">2</td>
                  <td className="num">0%</td>
                  <td className="num">0,113</td>
                  <td className="num">0,28 / 0,07</td>
                </tr>
                <tr className="destaque">
                  <td>K-Proto γ=1,5</td>
                  <td className="num">5</td>
                  <td className="num">0%</td>
                  <td className="num">0,114</td>
                  <td className="num">0,43 / 0,43</td>
                </tr>
                <tr>
                  <td>DBSCAN Gow.</td>
                  <td className="num">18</td>
                  <td className="num">36%</td>
                  <td className="num">0,536</td>
                  <td className="num">0,20 / 1,00</td>
                </tr>
                <tr>
                  <td>DBSCAN 6D</td>
                  <td className="num">3</td>
                  <td className="num">7%</td>
                  <td className="num">0,056</td>
                  <td className="num">0,26 / 0,05</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div className="card accent">
            <h3>Veredito Técnico</h3>
            <p className="texto compacto">
              <strong>K-Means</strong> separa só suporte; <strong>DBSCAN Gower</strong> separa só categorias (com 36% ruído); <strong>K-Prototypes (k=5, γ=1,5)</strong> é o único que equilibra números (<code>0,43</code>) e categorias (<code>0,43</code>) cobrindo 100% dos clientes!
            </p>
          </div>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 22: BOX PLOTS K-PROTOTYPES ---------- */
    <SlideBase
      key={22}
      numero={22}
      integrante={5}
      kicker="6. Perfilamento Exploratório (Slides 7 e 11)"
      titulo="Perguntas aos Clusters: Box Plots das 6 Variáveis Numéricas"
      subtitulo="Distribuição de tempo de casa, mensalidade, atrasos e chamados nos 5 clusters do K-Prototypes"
      visivel={isVisible(22)}
    >
      <Figura
        src="15_etapa6_boxplots_kprototypes.png"
        alt="Box plots das variáveis numéricas por cluster no K-Prototypes"
        legenda="Losangos brancos indicam a média; traço central indica a mediana de cada cluster (C1 a C5)."
      />
      <div className="cols-3">
        <div className="card soft">
          <h3>Mensalidade &amp; Tempo</h3>
          <p className="texto compacto">
            <strong>C1, C2 e C5</strong> pagam ~R$ 95–97 (Fibra); <strong>C3 e C4</strong> pagam ~R$ 65 (Básico). <strong>C1</strong> (30,7m) e <strong>C3</strong> (28,1m) são veteranos; <strong>C4/C5</strong> (~19m) mais recentes.
          </p>
        </div>
        <div className="card soft">
          <h3>Atrasos (6 meses)</h3>
          <p className="texto compacto">
            <strong>C1</strong> tem a maior inadimplência média (<strong>1,50</strong>), enquanto <strong>C2</strong> quase nunca atrasa (<strong>0,43</strong> — mediana <strong>zero</strong>!).
          </p>
        </div>
        <div className="card soft">
          <h3>Volume de Chamados</h3>
          <p className="texto compacto">
            <strong>C5</strong> explode em suporte (<strong>3,80</strong> em 90d, mediana 4); <strong>C4</strong> tem atrito moderado (2,24); <strong>C3</strong> quase zero (0,63).
          </p>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 23: HEATMAP 5 PERSONAS + OUTLIERS DBSCAN ---------- */
    <SlideBase
      key={23}
      numero={23}
      integrante={5}
      kicker="6. Perfis Descobertos (100% sem Churn)"
      titulo="As 5 Personas do K-Prototypes e o Perfil dos Outliers DBSCAN"
      subtitulo="Mapa de calor numérico (Z-score) + categórico (%) e caracterização do ruído (−1)"
      visivel={isVisible(23)}
    >
      <div className="cols-2-chart-lg" style={{ flex: 1.15 }}>
        <Figura
          src="16_etapa6_heatmap_perfis_kprototypes.png"
          alt="Mapa de calor de perfis dos 5 clusters do K-Prototypes"
          legenda="Esquerda: Z-score médio (vermelho = acima da média; azul = abaixo). Direita: % de cada categoria no cluster."
        />
        <Figura
          src="18_etapa6_dbscan_ruido_vs_denso.png"
          alt="Perfil Z-score dos outliers DBSCAN 6D"
          legenda="Outliers (−1) DBSCAN 6D: +1,3 a +1,5 DP em chamados e +0,6 DP em atrasos."
        />
      </div>

      <div className="cols-5">
        <div className="card soft" style={{ padding: '12px 14px' }}>
          <h3 style={{ fontSize: 17, marginBottom: 6 }}>C1 (23,9%) • Fibra Mensal c/ Atraso</h3>
          <p className="texto" style={{ fontSize: 15 }}>98% Fibra • R$ 97 • 75% Mensal • 51% Boleto • <strong>atraso 1,50</strong>.</p>
        </div>
        <div className="card ok" style={{ padding: '12px 14px' }}>
          <h3 style={{ fontSize: 17, marginBottom: 6 }}>C2 (19,1%) • Fibra Fidelizado</h3>
          <p className="texto" style={{ fontSize: 15 }}>93% Fibra • <strong>78% Anual/Bienal</strong> • <strong>72% Déb. Auto</strong> • atraso 0,43.</p>
        </div>
        <div className="card soft" style={{ padding: '12px 14px' }}>
          <h3 style={{ fontSize: 17, marginBottom: 6 }}>C3 (25,5%) • Básico Tranquilo</h3>
          <p className="texto" style={{ fontSize: 15 }}>98% s/ Fibra • R$ 65 • 28m • <strong>quase zero chamados</strong> (0,63).</p>
        </div>
        <div className="card soft" style={{ padding: '12px 14px' }}>
          <h3 style={{ fontSize: 17, marginBottom: 6 }}>C4 (15,4%) • Básico c/ Atrito</h3>
          <p className="texto" style={{ fontSize: 15 }}>95% s/ Fibra • R$ 65 • recente (19m) • <strong>suporte 2,24</strong> em 90d.</p>
        </div>
        <div className="card danger" style={{ padding: '12px 14px' }}>
          <h3 style={{ fontSize: 17, marginBottom: 6 }}>C5 (16,0%) • Fibra em Crise</h3>
          <p className="texto" style={{ fontSize: 15 }}>90% Fibra • R$ 95 • recente (19m) • <strong>3,80 chamados/90d</strong>.</p>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 24: PODA E IMPORTÂNCIA GINI ---------- */
    <SlideBase
      key={24}
      numero={24}
      integrante={5}
      kicker="7. Árvore de Decisão Explicadora (Slide 8)"
      titulo="Árvore como Explicador: Pré + Pós-Poda e Importância Gini"
      subtitulo="Alvo da árvore = rótulos dos clusters (jamais churn!) • Combinando max_depth + ccp_alpha (Slide 48 Árvores)"
      visivel={isVisible(24)}
    >
      <div style={{ flex: 1, minHeight: 0, display: 'flex' }}>
        <Figura
          src="19_etapa7_poda_fidelidade_vs_folhas.png"
          alt="Curva de poda fidelidade vs folhas"
          legenda="K-Prototypes: 475 folhas sem poda → 10 folhas (CV = 78,5%). K-Means: 55 → 5 folhas (CV = 97,4%)."
        />
      </div>
      <div style={{ flex: 1, minHeight: 0, display: 'flex' }}>
        <Figura
          src="22_etapa7_importancia_variaveis.png"
          alt="Importância Gini comparando K-Means, K-Prototypes e DBSCAN"
          legenda="K-Means = 100% chamados | K-Prototypes = fibra + suporte + contrato + débito | DBSCAN Gower = 100% categóricas."
        />
      </div>
      <div className="takeaway">
        <strong>Síntese visual do projeto:</strong> Apenas o <strong>K-Prototypes</strong> integra produto (<code>fibra_optica</code> 37,7%), suporte (51,7%), contrato (8,1%) e pagamento (2,6%) na mesma segmentação.
      </div>
    </SlideBase>,

    /* ---------- SLIDE 25: ÁRVORE PODADA E REGRAS SE-ENTÃO ---------- */
    <SlideBase
      key={25}
      numero={25}
      integrante={5}
      kicker="7. Regras Extraídas em Python (Estilo Slide 51)"
      titulo="Árvore Podada e Regras SE-ENTÃO dos Perfis Descobertos"
      subtitulo="Regras legíveis na escala original com cobertura e pureza por folha (K-Prototypes + Outliers DBSCAN)"
      visivel={isVisible(25)}
    >
      <div className="cols-2-wide-left">
        <Figura
          src="20_etapa7_arvore_kprototypes.png"
          alt="Árvore de decisão podada do K-Prototypes"
          legenda="Árvore podada do K-Prototypes (10 folhas, depth = 4, ccp_alpha = 0,0098, CV = 78,5%)."
        />

        <div className="pilha">
          <div className="regra-lista">
            <div className="regra-item">
              <div className="regra-topo">
                <span className="regra-titulo">C1 — Fibra Mensal (R01 • 960 cli)</span>
                <span className="regra-pureza">80,6% pureza</span>
              </div>
              <div className="regra-texto">SE fibra == Sim E chamados_60d &lt;= 1,5 E contrato == 'Mensal'</div>
            </div>

            <div className="regra-item">
              <div className="regra-topo">
                <span className="regra-titulo">C2 — Fibra Fidelizado (R04 • 412 cli)</span>
                <span className="regra-pureza">82,8% pureza</span>
              </div>
              <div className="regra-texto">SE fibra == Sim E chamados_60d &lt;= 1,5 E contrato != 'Mensal' E débito == Sim</div>
            </div>

            <div className="regra-item">
              <div className="regra-topo">
                <span className="regra-titulo">C3 — Básico Tranquilo (R05 • 1.102 cli)</span>
                <span className="regra-pureza">94,2% pureza</span>
              </div>
              <div className="regra-texto">SE fibra == Não E chamados_90d &lt;= 1,5 E chamados_30d &lt;= 0,5</div>
            </div>

            <div className="regra-item">
              <div className="regra-topo">
                <span className="regra-titulo">C4 — Básico c/ Atrito (R07 • 770 cli)</span>
                <span className="regra-pureza">76,2% pureza</span>
              </div>
              <div className="regra-texto">SE fibra == Não E chamados_90d &gt; 1,5 E chamados_60d &gt; 0,5</div>
            </div>

            <div className="regra-item">
              <div className="regra-topo">
                <span className="regra-titulo">C5 — Fibra em Crise (R09 • 430 cli)</span>
                <span className="regra-pureza">95,6% pureza</span>
              </div>
              <div className="regra-texto">SE fibra == Sim E chamados_60d &gt; 1,5 E chamados_30d &gt; 1,5</div>
            </div>

            <div className="regra-item" style={{ borderLeftColor: '#c85a17', background: '#fdf5ef' }}>
              <div className="regra-topo">
                <span className="regra-titulo">Bônus — Outliers DBSCAN 6D (R03 + R05 • 181 cli)</span>
                <span className="regra-pureza">100,0% pureza</span>
              </div>
              <div className="regra-texto">SE chamados_30d &gt; 2,5 (125 cli) OU atrasos_6m &gt; 3,5 (56 cli) → Outlier (−1)</div>
            </div>
          </div>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 26: CONCLUSÕES E RECOMENDAÇÕES ---------- */
    <SlideBase
      key={26}
      numero={26}
      integrante={5}
      kicker="8. Conclusões e Recomendações Finais"
      titulo="Síntese Estratégica: Qual Arquitetura Recomendamos?"
      subtitulo="Solução combinada 100% não-supervisionada, auditada por 26 testes automatizados e reprodutível"
      visivel={isVisible(26)}
    >
      <div className="cols-2">
        <div className="pilha">
          <div className="card ok">
            <h3>Arquitetura Recomendada para a Operadora</h3>
            <ul className="lista compacta">
              <li><strong>Motor Principal — K-Prototypes (k = 5, γ = 1,50):</strong> segmentação comercial completa de 100% da base equilibrando dados numéricos (<code>R² = 0,431</code>) e categóricos (<code>V = 0,432</code>) com Razão Inter/Intra Gower = <code>1,448</code>.</li>
              <li><strong>Radar Complementar — DBSCAN 6D (eps = 1,20, minPts = 20):</strong> detecção automática de casos operacionais extremos (−1) com 100% de pureza nas regras de alerta.</li>
              <li><strong>Baseline Numérico — K-Means (k = 2, k-means++, n_init = 20):</strong> referência rápida e ultraestável (<code>ARI = 0,9993</code>) para triagem binária de suporte.</li>
            </ul>
          </div>

          <div className="card soft">
            <h3>Impacto dos Refinamentos Realizados</h3>
            <ul className="lista compacta">
              <li><strong>Normalização Z-score:</strong> eliminou distorção de variância &gt; 370×.</li>
              <li><strong>Diagnóstico incremental:</strong> revelou o peso da colinearidade nos chamados acumulados.</li>
              <li><strong>Calibração de γ e poda:</strong> +31% na Silhouette Gower e 475 → 10 folhas legíveis.</li>
            </ul>
          </div>
        </div>

        <div className="card accent">
          <h3>Ações de Negócio Sugeridas pelos Perfis (sem usar churn)</h3>
          <table className="tabela compacta">
            <thead>
              <tr>
                <th>Segmento</th>
                <th>Foco Operacional</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>C5 — Fibra em Crise</strong><br />(16,0% • 3,80 chamados/90d)</td>
                <td>Força-tarefa técnica proativa e revisão de rede/instalação para clientes recentes de fibra.</td>
              </tr>
              <tr>
                <td><strong>C1 — Fibra Mensal c/ Atraso</strong><br />(23,9% • atraso 1,50 • Boleto)</td>
                <td>Campanha de migração para contrato Anual + Débito Automático (perfil do <strong>C2</strong>).</td>
              </tr>
              <tr>
                <td><strong>C4 — Básico c/ Atrito</strong><br />(15,4% • recente • 2,24 chamados)</td>
                <td>Acompanhamento de onboarding nos primeiros meses e oferta controlada de upgrade.</td>
              </tr>
              <tr>
                <td><strong>C2 &amp; C3 — Base Saudável</strong><br />(44,6% somados)</td>
                <td>Manutenção de relacionamento, fidelização e baixo custo de atendimento.</td>
              </tr>
              <tr className="destaque">
                <td><strong>Outliers DBSCAN (−1)</strong><br />(3+ chamados/30d ou 4+ atrasos)</td>
                <td>Fila prioritária imediata de auditoria técnica/financeira antes do desgaste extremo.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div className="takeaway">
        <strong>Entregáveis concluídos:</strong> Código modular em <code>src/</code> • Notebook executado em <code>notebooks/miniprojeto3_clustering_churn.ipynb</code> • 26/26 testes <code>pytest</code> OK • Apresentação HTML+React &amp; PDF.
      </div>
    </SlideBase>,
  ];
}
