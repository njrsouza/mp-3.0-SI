import React from 'react';
import { Figura, INFO_INTEGRANTES, SlideBase } from '../componentes/SlideBase.jsx';

export function slidesIntegrante1(isVisible) {
  return [
    /* ---------- SLIDE 1: CAPA ---------- */
    <section
      key={1}
      className={`slide slide-capa int-1 ${isVisible(1) ? '' : 'oculto-tela'}`}
      data-slide={1}
      data-integrante={1}
      style={isVisible(1) ? undefined : { display: 'none' }}
    >
      <div className="capa-topo">
        <span className="capa-inst">Centro de Informática — CIn | UFPE • Sistemas Inteligentes</span>
        <span className="capa-pill">MINI-PROJETO 3 • NÃO-SUPERVISIONADO</span>
      </div>

      <h1 className="capa-titulo">
        Descoberta de Perfis de Clientes via Clustering Não-Supervisionado
      </h1>
      <p className="capa-subtitulo">
        Comparação sistemática entre K-Means, K-Prototypes e DBSCAN sobre dados reais tratados no MP1,
        com avaliação por 5 métricas e extração de regras SE-ENTÃO via Árvore de Decisão.
      </p>

      <div className="capa-meta">
        <div className="capa-chip">
          <strong>Professor:</strong> Germano C. Vasconcelos
        </div>
        <div className="capa-chip">
          <strong>Base:</strong> Coorte Principal MP1 (4.976 clientes • 10 atributos • 0 nulos)
        </div>
        <div className="capa-chip">
          <strong>Conformidade:</strong> 100% sem coluna <code>churn</code> (26 testes OK)
        </div>
      </div>

      <div className="capa-agenda">
        {[1, 2, 3, 4, 5].map((n) => {
          const info = INFO_INTEGRANTES[n];
          return (
            <div key={n} className="agenda-item" style={{ '--cor-bloco': info.cor }}>
              <div className="ag-tag">{info.nome}</div>
              <div className="ag-slides">{info.slides}</div>
              <div className="ag-desc">{info.bloco}</div>
            </div>
          );
        })}
      </div>
    </section>,

    /* ---------- SLIDE 2: BASE MP1 E GARANTIA ANTI-VAZAMENTO ---------- */
    <SlideBase
      key={2}
      numero={2}
      integrante={1}
      kicker="1. Contexto e Dados"
      titulo="Base Real do MP1 e Garantia Estrita Não-Supervisionada"
      subtitulo="Partimos da saída imputada do Miniprojeto 1 removendo obrigatoriamente churn e qualquer vazamento"
      visivel={isVisible(2)}
    >
      <div className="kpi-row">
        <div className="kpi">
          <div className="kpi-label">Coorte Principal</div>
          <div className="kpi-val">4.976</div>
          <div className="kpi-sub">de 4.990 elegíveis (14 novos &lt;60d fora)</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Preditores Mantidos</div>
          <div className="kpi-val">10</div>
          <div className="kpi-sub">6 numéricos • 2 categóricos • 2 binários</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Colunas Removidas</div>
          <div className="kpi-val">23</div>
          <div className="kpi-sub">incluindo churn e data_ocorrencia_churn</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Valores Ausentes</div>
          <div className="kpi-val">0</div>
          <div className="kpi-sub">base limpa e imputada no MP1</div>
        </div>
      </div>

      <div className="cols-2">
        <div className="card danger">
          <h3>Por que removemos 23 colunas? (Regra Eliminatória)</h3>
          <ul className="lista compacta">
            <li><strong>Alvo e vazamento (2):</strong> <code>churn</code> e <code>data_ocorrencia_churn</code> — removidos na carga e bloqueados por asserções em <code>pytest</code>.</li>
            <li><strong>Identificadores (2):</strong> <code>id_cliente</code> e <code>source_rows</code> (matrícula/auditoria).</li>
            <li><strong>Constantes na coorte (4):</strong> <code>data_corte</code>, <code>coorte</code>, <code>exposicao_30d/60d</code> (variância zero).</li>
            <li><strong>Redundância perfeita (2):</strong> <code>tempo_cliente_dias</code> (corr = 1,000 com meses) e <code>data_aquisicao</code>.</li>
            <li><strong>Metadados do MP1 (13):</strong> <code>partition</code>, <code>status_suporte</code>, <code>exposicao_90d</code> e 10 flags <code>imputed_*</code> (evita agrupar por falhas de cadastro).</li>
          </ul>
        </div>

        <div className="card soft">
          <h3>Os 10 Preditores Comportamentais e Cadastrais</h3>
          <table className="tabela compacta">
            <thead>
              <tr>
                <th>Tipo</th>
                <th>Variáveis</th>
                <th>Perfil Geral (n = 4.976)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Numéricas (6)</strong></td>
                <td><code>tempo_cliente_meses</code>, <code>mensalidade_rs</code>, <code>atrasos_6m</code>, <code>chamados_30d/60d/90d</code></td>
                <td>Média 24,8m • R$ 83,41 • 1,05 atrasos • 1,71 chamados/90d</td>
              </tr>
              <tr>
                <td><strong>Categóricas (2)</strong></td>
                <td><code>tipo_contrato</code><br /><code>forma_pagamento</code></td>
                <td>Mensal 55,6% • Anual 24,1% • Bienal 20,4%<br />Boleto 39,7% • Cartão 34,8% • Pix 25,5%</td>
              </tr>
              <tr>
                <td><strong>Binárias (2)</strong></td>
                <td><code>fibra_optica</code><br /><code>debito_automatico</code></td>
                <td>Sim: 56,8% (2.826)<br />Sim: 39,7% (1.973)</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div className="takeaway">
        <strong>Garantia metodológica:</strong> Excluir os 14 novos preserva exposição completa em <code>chamados_60d/90d</code>, e <code>assert_strictly_unsupervised()</code> garante 0% de uso supervisionado.
      </div>
    </SlideBase>,

    /* ---------- SLIDE 3: NORMALIZAÇÃO ---------- */
    <SlideBase
      key={3}
      numero={3}
      integrante={1}
      kicker="1. Pré-processamento para Distâncias"
      titulo="Por que Normalizar? Escalas Originais vs. StandardScaler"
      subtitulo="Sem padronizar, variáveis em reais e meses esmagam atrasos e chamados na distância Euclidiana"
      visivel={isVisible(3)}
    >
      <div className="cols-2-chart">
        <Figura
          src="01_etapa1_escalas_antes_depois.png"
          alt="Escalas antes e depois do StandardScaler"
          legenda="Box plots das 6 variáveis numéricas na unidade original (esquerda) e padronizadas em Z-score (direita)."
        />
        <div className="pilha">
          <div className="card soft">
            <h3>Desigualdade real de escalas</h3>
            <table className="tabela compacta">
              <thead>
                <tr>
                  <th>Variável</th>
                  <th className="num">Faixa</th>
                  <th className="num">DP (σ)</th>
                </tr>
              </thead>
              <tbody>
                <tr className="destaque">
                  <td><code>mensalidade_rs</code></td>
                  <td className="num">49,9–136,4</td>
                  <td className="num">18,31</td>
                </tr>
                <tr>
                  <td><code>tempo_cliente_meses</code></td>
                  <td className="num">2–72</td>
                  <td className="num">15,50</td>
                </tr>
                <tr>
                  <td><code>chamados_90d</code></td>
                  <td className="num">0–10</td>
                  <td className="num">1,43</td>
                </tr>
                <tr>
                  <td><code>chamados_60d</code></td>
                  <td className="num">0–9</td>
                  <td className="num">1,13</td>
                </tr>
                <tr>
                  <td><code>atrasos_6m</code></td>
                  <td className="num">0–5</td>
                  <td className="num">0,95</td>
                </tr>
                <tr>
                  <td><code>chamados_30d</code></td>
                  <td className="num">0–7</td>
                  <td className="num">0,80</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div className="card accent">
            <h3>Impacto numérico direto</h3>
            <p className="texto compacto">
              A variância de <code>mensalidade_rs</code> (335,3) é <strong>&gt; 370× maior</strong> que a de <code>atrasos_6m</code> (0,90) e <strong>&gt; 520× maior</strong> que a de <code>chamados_30d</code> (0,64).
              Com <strong>StandardScaler</strong> (<code>z = (x − μ)/σ</code>), todas ficam com <strong>média 0 e DP 1</strong>.
            </p>
          </div>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 4: MULTICOLINEARIDADE E VISÕES ---------- */
    <SlideBase
      key={4}
      numero={4}
      integrante={1}
      kicker="1. Diagnóstico e Representação dos Dados"
      titulo="Multicolinearidade nas Janelas de Suporte e Visões Preparadas"
      subtitulo="Janelas acumuladas (30d <= 60d <= 90d) geram contagem tripla na distância Euclidiana"
      visivel={isVisible(4)}
    >
      <div className="cols-2-chart">
        <Figura
          src="02_etapa1_correlacao_chamados.png"
          alt="Correlação nas janelas acumuladas vs incrementais"
          legenda="Correlação de Pearson cai de 0,62–0,83 (janelas acumuladas) para 0,05–0,06 (incrementos disjuntos)."
        />
        <div className="pilha">
          <div className="card soft">
            <h3>Insight de Engenharia</h3>
            <ul className="lista compacta">
              <li>Um chamado nos últimos 30 dias é contado <strong>3 vezes</strong> (em 30d, 60d e 90d), criando correlações de <strong>0,75</strong> e <strong>0,83</strong>.</li>
              <li>Criamos também uma visão <strong>incremental disjunta</strong> (<code>0–30d</code>, <code>31–60d</code>, <code>61–90d</code>), onde a correlação cai para <strong>0,05–0,06</strong>, para testar o impacto nos clusters.</li>
            </ul>
          </div>
          <div className="card">
            <h3>Visões desenhadas para cada algoritmo</h3>
            <ul className="lista compacta">
              <li><strong>Numérica Z-score (6 cols):</strong> K-Means e DBSCAN clássicos.</li>
              <li><strong>Mista One-Hot (14 cols):</strong> Z-score e MinMax [0,1] para testar K-Means com categóricas.</li>
              <li><strong>Mista Nativa (10 cols) + Gower:</strong> K-Prototypes (6 num + 4 cat) e DBSCAN misto.</li>
            </ul>
          </div>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 5: METODOLOGIA DE AVALIAÇÃO (5 MÉTRICAS + WITHIN/BETWEEN) ---------- */
    <SlideBase
      key={5}
      numero={5}
      integrante={1}
      kicker="2. Metodologia de Avaliação"
      titulo="Como Avaliar sem Gabarito? Relação Within-Between e 5 Métricas"
      subtitulo="Critério de escolha de k pela maioria das 5 métricas (Slide 7) + distâncias Intra e Inter-cluster"
      visivel={isVisible(5)}
    >
      <div className="cols-2-wide-left">
        <div className="card soft">
          <h3>As 5 Métricas de Escolha de k (Votação pela Maioria)</h3>
          <table className="tabela compacta">
            <thead>
              <tr>
                <th>Métrica</th>
                <th>O que mede</th>
                <th>Ótimo</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>1. Elbow (SSE / Custo)</strong></td>
                <td>Soma de erros internos; detectamos o joelho geometricamente (Kneedle).</td>
                <td><strong>Joelho</strong></td>
              </tr>
              <tr>
                <td><strong>2. Silhouette</strong></td>
                <td>Coesão vs. separação ao vizinho mais próximo (−1 a +1); suporta Gower.</td>
                <td><strong>MAIOR</strong></td>
              </tr>
              <tr>
                <td><strong>3. Calinski-Harabasz</strong></td>
                <td>Razão dispersão Between / dispersão Within ajustada por k.</td>
                <td><strong>MAIOR</strong></td>
              </tr>
              <tr>
                <td><strong>4. Davies-Bouldin</strong></td>
                <td>Similaridade média de cada cluster com seu vizinho mais próximo.</td>
                <td><strong>MENOR</strong></td>
              </tr>
              <tr>
                <td><strong>5. BIC (Ref. Mazzanti)</strong></td>
                <td><code>ln(L) − (p/2)·ln(n)</code> — ajuste descontando penalidade por nº de clusters.</td>
                <td><strong>MAIOR*</strong></td>
              </tr>
            </tbody>
          </table>
          <p className="texto compacto" style={{ marginTop: 10, fontSize: 16.5, color: '#606e80' }}>
            *Seguindo exatamente o notebook de referência do Slide 7 (<em>Are You Still Using the Elbow Method?</em>), onde maior BIC é melhor. Em empate de votos, desempate transparente pela maior Silhouette.
          </p>
        </div>

        <div className="pilha">
          <div className="card accent">
            <h3>Princípio Within vs. Between (Slides 20–21)</h3>
            <ul className="lista compacta">
              <li><strong>Baixo Intra-cluster (Within):</strong> clientes do mesmo grupo estão compactos e parecidos.</li>
              <li><strong>Alto Inter-cluster (Between):</strong> clusters distintos estão bem afastados entre si.</li>
              <li><strong>Razão Inter / Intra:</strong> quanto maior que 1, melhor a estrutura geométrica.</li>
            </ul>
          </div>
          <div className="card">
            <h3>Régua Justa para Dados Mistos e Ruído</h3>
            <ul className="lista compacta">
              <li><strong>Distância de Gower [0, 1]:</strong> avalia simultaneamente as 6 numéricas e as 4 categóricas na comparação final.</li>
              <li><strong>Ruído DBSCAN (−1):</strong> contabilizado à parte (<code>% ruído</code>) e excluído dos índices internos.</li>
            </ul>
          </div>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 6: VALIDAÇÃO SINTÉTICA ---------- */
    <SlideBase
      key={6}
      numero={6}
      integrante={1}
      kicker="2. Validação do Módulo de Métricas"
      titulo="Validação Controlada: Todas as 5 Métricas Recuperam k = 4"
      subtitulo="Teste em base sintética (n = 600, 4 grupos conhecidos) antes de aplicar aos 4.976 clientes reais"
      visivel={isVisible(6)}
    >
      <Figura
        src="03_etapa2_validacao_metricas_sintetico.png"
        alt="Validação das 5 métricas em exemplo controlado k=4"
        legenda="Consenso unânime 5/5 em k = 4: Silhouette = 0,7705 | CH = 5.629,7 | DB = 0,3241 | BIC = −2.151,8 | Razão Inter/Intra = 6,73."
      />
      <div className="takeaway">
        <strong>Pronto para os dados reais:</strong> Módulo validado com 11 testes unitários. A seguir, o <strong>Integrante 2</strong> aplica estas 5 réguas ao primeiro algoritmo sobre os 4.976 clientes: <strong>K-Means</strong>.
      </div>
    </SlideBase>,
  ];
}
