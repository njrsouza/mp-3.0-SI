import React from 'react';
import { Figura, SlideBase } from '../componentes/SlideBase.jsx';

export function slidesIntegrante2(isVisible) {
  return [
    /* ---------- SLIDE 7: K-MEANS 5 MÉTRICAS ---------- */
    <SlideBase
      key={7}
      numero={7}
      integrante={2}
      kicker="3. Algoritmo 1 — K-Means"
      titulo="K-Means: Escolha de k pelas 5 Métricas (k = 2..10)"
      subtitulo="Particionamento por centróides (distância Euclidiana) sobre as 6 variáveis numéricas padronizadas"
      visivel={isVisible(7)}
    >
      <div className="cols-2-chart-lg">
        <Figura
          src="04_etapa3_kmeans_5metricas.png"
          alt="Painel das 5 métricas do K-Means"
          legenda="Comparação das 5 métricas: Numéricas padrão (azul) vs. janelas incrementais de chamados (laranja)."
        />
        <div className="pilha">
          <div className="card soft">
            <h3>Votação (Numéricas Padrão)</h3>
            <table className="tabela compacta">
              <thead>
                <tr>
                  <th>Métrica</th>
                  <th className="num">Voto</th>
                  <th className="num">Valor</th>
                </tr>
              </thead>
              <tbody>
                <tr className="destaque">
                  <td>Silhouette</td>
                  <td className="num">k = 2</td>
                  <td className="num">0,2807</td>
                </tr>
                <tr className="destaque">
                  <td>Calinski-Harabasz</td>
                  <td className="num">k = 2</td>
                  <td className="num">1.933,7</td>
                </tr>
                <tr>
                  <td>Elbow (SSE)</td>
                  <td className="num">k = 5</td>
                  <td className="num">14.994</td>
                </tr>
                <tr>
                  <td>Davies-Bouldin</td>
                  <td className="num">k = 5</td>
                  <td className="num">1,389</td>
                </tr>
                <tr>
                  <td>BIC (Mazzanti)</td>
                  <td className="num">k = 10</td>
                  <td className="num">−52.230</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div className="card accent">
            <h3>Decisão Transparente</h3>
            <p className="texto compacto">
              Empate <strong>2×2</strong> entre <strong>k = 2</strong> e <strong>k = 5</strong>. Pelo critério de desempate pela maior Silhouette (que despenca de <code>0,281</code> para <code>0,190</code> em k=3..5), selecionamos <strong>k = 2</strong>.
            </p>
          </div>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 8: SENSIBILIDADE À INICIALIZAÇÃO ---------- */
    <SlideBase
      key={8}
      numero={8}
      integrante={2}
      kicker="3. Variação Paramétrica — K-Means"
      titulo="Impacto da Inicialização: random vs. k-means++ (Slides 16–18)"
      subtitulo="Experimento com 15 sementes independentes em k = 2 comprova a necessidade de múltiplos restarts"
      visivel={isVisible(8)}
    >
      <div className="cols-2-wide-left">
        <div className="card soft">
          <h3>Resultados em 15 Sementes Independentes (k = 2)</h3>
          <table className="tabela">
            <thead>
              <tr>
                <th>Inicialização</th>
                <th className="num">n_init</th>
                <th className="num">Inércia Máx</th>
                <th className="num">DP Inércia</th>
                <th className="num">Iter.</th>
                <th className="num">ARI Médio</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><code>random</code></td>
                <td className="num">1</td>
                <td className="num">21.498,6</td>
                <td className="num">0,11</td>
                <td className="num">11,73</td>
                <td className="num">0,9951</td>
              </tr>
              <tr>
                <td><code>random</code></td>
                <td className="num">10</td>
                <td className="num">21.498,4</td>
                <td className="num">0,03</td>
                <td className="num">7,40</td>
                <td className="num">0,9979</td>
              </tr>
              <tr>
                <td><code>k-means++</code></td>
                <td className="num">1</td>
                <td className="num" style={{ color: '#b42318', fontWeight: 700 }}>26.327,0</td>
                <td className="num" style={{ color: '#b42318', fontWeight: 700 }}>1.204,4</td>
                <td className="num">9,67</td>
                <td className="num" style={{ color: '#b42318', fontWeight: 700 }}>0,8609</td>
              </tr>
              <tr>
                <td><code>k-means++</code></td>
                <td className="num">10</td>
                <td className="num">21.498,4</td>
                <td className="num">0,03</td>
                <td className="num">7,00</td>
                <td className="num">0,9980</td>
              </tr>
              <tr className="destaque">
                <td><code>k-means++</code></td>
                <td className="num">20</td>
                <td className="num">21.498,3</td>
                <td className="num">0,01</td>
                <td className="num">6,67</td>
                <td className="num">0,9993</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="pilha">
          <div className="card danger">
            <h3>Alerta comprovado na prática</h3>
            <p className="texto compacto">
              Com <code>n_init = 1</code>, até o <code>k-means++</code> caiu em um <strong>mínimo local +22% pior</strong> (inércia 26.327 vs. 21.498; ARI mínimo = <code>−0,0002</code>), gerando uma fronteira completamente diferente.
            </p>
          </div>
          <div className="card ok">
            <h3>Solução adotada (Slide 18 da aula)</h3>
            <p className="texto compacto">
              Fixar <code>init='k-means++'</code> com <code>n_init = 20</code> elevou a reprodutibilidade para <strong>ARI = 0,9993</strong> (praticamente determinístico) e cortou quase pela metade as iterações até convergir (<code>6,67</code> vs. <code>11,73</code>).
            </p>
          </div>
        </div>
      </div>

      <div className="takeaway">
        <strong>Validação da teoria:</strong> Executar o K-Means múltiplas vezes (<code>n_init &gt;= 10</code>) é indispensável para neutralizar mínimos locais da inicialização aleatória.
      </div>
    </SlideBase>,

    /* ---------- SLIDE 9: VARIAÇÃO DE REPRESENTAÇÕES ---------- */
    <SlideBase
      key={9}
      numero={9}
      integrante={2}
      kicker="3. Variação Paramétrica — K-Means"
      titulo="O Dilema das Variáveis Categóricas e dos Chamados no K-Means"
      subtitulo="Comparação de 4 representações revela por que o K-Means não resolve bem bases mistas"
      visivel={isVisible(9)}
    >
      <Figura
        src="05_etapa3_kmeans_variacao_parametrica.png"
        alt="Variação paramétrica do K-Means nas 4 representações e inicialização"
        legenda="Silhouette Euclidiana, Razão Inter/Intra nas 4 visões (k = 2..10) e estabilidade de inicialização."
      />
      <div className="cols-3">
        <div className="card soft">
          <h3>Mista One-Hot + Z-score</h3>
          <p className="texto compacto">
            Concordância <strong>ARI = 0,933</strong> com o numérico puro! Dummies <code>&#123;0,1&#125;</code> têm variância ≤ 0,25 e são <strong>quase ignoradas</strong> (V Cramér = 0,074).
          </p>
        </div>
        <div className="card soft">
          <h3>Mista One-Hot + MinMax</h3>
          <p className="texto compacto">
            Extremo oposto: numéricas em <code>[0,1]</code> perdem variância (~0,04), dummies dominam e empurram 3/5 métricas para <strong>k = 10</strong>.
          </p>
        </div>
        <div className="card soft">
          <h3>Chamados Incrementais</h3>
          <p className="texto compacto">
            Sem contagem tripla, a Silhouette cai de <code>0,281</code> para <code>0,176</code> (k=7; ARI = 0,105) — prova de que k=2 é guiado pelo suporte acumulado.
          </p>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 10: RESULTADO PCA + INTRA/INTER ---------- */
    <SlideBase
      key={10}
      numero={10}
      integrante={2}
      kicker="3. Resultados — K-Means Selecionado (k = 2)"
      titulo="Clusters Formados no K-Means e Distâncias Intra/Inter-Cluster"
      subtitulo="Separação nítida ao longo do eixo PC1 (42,9% da variância), mas cega para variáveis categóricas"
      visivel={isVisible(10)}
    >
      <div className="cols-2-chart">
        <Figura
          src="06_etapa3_kmeans_pca_clusters.png"
          alt="Projeção PCA 2D e tamanhos dos clusters do K-Means"
          legenda="Projeção PCA 2D com centróides (X) e distribuição de clientes nos 2 clusters."
        />
        <div className="pilha">
          <div className="kpi-row">
            <div className="kpi">
              <div className="kpi-label">Intra Centróide</div>
              <div className="kpi-val">1,975</div>
              <div className="kpi-sub">Euclidiana 6D</div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Inter Centróides</div>
              <div className="kpi-val">2,824</div>
              <div className="kpi-sub">Razão par-a-par: 1,446</div>
            </div>
          </div>
          <div className="card soft">
            <h3>Perfil Resumido dos 2 Grupos</h3>
            <ul className="lista compacta">
              <li><strong>Cluster 1 (1.501 cli • 30,2%):</strong> alta demanda de suporte (média <strong>3,30</strong> chamados/90d), mais recente (19,8m), mensalidade R$ 88,12.</li>
              <li><strong>Cluster 2 (3.475 cli • 69,8%):</strong> base tranquila (média <strong>1,03</strong> chamados/90d), mais antiga (27,0m), mensalidade R$ 81,38.</li>
            </ul>
          </div>
          <div className="card danger">
            <h3>Ponto fraco na métrica mista (Gower)</h3>
            <p className="texto compacto">
              Avaliado nas 10 variáveis (Gower): <strong>Silhouette = 0,112</strong>, <strong>Razão Inter/Intra = 1,135</strong> e <strong>V de Cramér = 0,063</strong> (contrato, pagamento e débito quase não mudam entre C1 e C2).
            </p>
          </div>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 11: BALANÇO DO K-MEANS ---------- */
    <SlideBase
      key={11}
      numero={11}
      integrante={2}
      kicker="3. Síntese — K-Means"
      titulo="Balanço do K-Means e Motivação para o K-Prototypes"
      subtitulo="Excelente referência numérica rápida, porém insuficiente para explorar a riqueza mista da base"
      visivel={isVisible(11)}
    >
      <div className="cols-2">
        <div className="card ok">
          <h3>Forças Confirmadas</h3>
          <ul className="lista">
            <li><strong>Velocidade e escalabilidade:</strong> convergiu em apenas <code>6,7</code> iterações sobre 4.976 clientes.</li>
            <li><strong>Altíssima estabilidade:</strong> <code>ARI = 0,9993</code> com <code>k-means++</code> e <code>n_init = 20</code>.</li>
            <li><strong>Separação numérica clara:</strong> identifica imediatamente o grande divisor de águas da base (clientes com alta vs. baixa intensidade de chamados).</li>
          </ul>
        </div>
        <div className="card danger">
          <h3>Limitações na Nossa Base Mista</h3>
          <ul className="lista">
            <li><strong>Cego para categóricas:</strong> <code>tipo_contrato</code>, <code>forma_pagamento</code> e <code>debito_automatico</code> ficaram misturados nos 2 grupos (V de Cramér = <code>0,063</code>).</li>
            <li><strong>Dilema de escala no One-Hot:</strong> Z-score apaga dummies; MinMax deixa dummies dominarem.</li>
            <li><strong>Baixa granularidade comercial:</strong> 2 macro-grupos não diferenciam fibra fidelizada vs. mensal com atraso vs. plano básico.</li>
          </ul>
        </div>
      </div>
      <div className="takeaway">
        <strong>Ponte para o Integrante 3:</strong> Para incorporar nativamente contrato, pagamento, fibra óptica e débito automático sem distorções de One-Hot, avançamos para o <strong>K-Prototypes</strong>.
      </div>
    </SlideBase>,
  ];
}
