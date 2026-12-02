import React from 'react';
import { Figura, SlideBase } from '../componentes/SlideBase.jsx';

export function slidesIntegrante4(isVisible) {
  return [
    /* ---------- SLIDE 17: DBSCAN CONCEITO + K-DISTANCE ---------- */
    <SlideBase
      key={17}
      numero={17}
      integrante={4}
      kicker="5. Algoritmo 3 — DBSCAN"
      titulo="DBSCAN: Densidade, Heurísticas de minPts e Gráfico k-distance"
      subtitulo="Sem fixar k previamente: calibramos minPts (D+1, 2·D) e estimamos ε pelo cotovelo (Slides 44–49)"
      visivel={isVisible(17)}
    >
      <Figura
        src="10_etapa5_dbscan_kdistance.png"
        alt="Gráficos k-distance para 6D numérico e 10D Gower"
        legenda="Distância ordenada até o k-ésimo vizinho mais próximo: cotovelos em ε ≈ 1,22–1,79 (6D Euclidiana) e ε ≈ 0,072–0,146 (10D Gower)."
      />
      <div className="cols-3">
        <div className="card soft">
          <h3>Core, Border e Noise (−1)</h3>
          <p className="texto compacto">
            Regiões com ≥ <code>minPts</code> no raio <code>ε</code> expandem por <em>reachability</em> e <em>connectivity</em>; pontos isolados viram <strong>ruído (−1)</strong>.
          </p>
        </div>
        <div className="card soft">
          <h3>Espaço Numérico 6D</h3>
          <p className="texto compacto">
            Heurísticas <code>D+1 = 7</code>, <code>2·D = 12</code> e maiores (<code>20, 30, 50</code>) para n = 4.976. Cotovelo central em <strong>ε ≈ 1,22–1,56</strong>.
          </p>
        </div>
        <div className="card soft">
          <h3>Dados Mistos 10D (Gower)</h3>
          <p className="texto compacto">
            Heurísticas <code>D+1 = 11</code>, <code>2·D = 20</code> e maiores (<code>30, 50, 80</code>). Cotovelo central em <strong>ε ≈ 0,072–0,121</strong>.
          </p>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 18: GRADE NUMÉRICA 6D ---------- */
    <SlideBase
      key={18}
      numero={18}
      integrante={4}
      kicker="5. Variação Paramétrica — DBSCAN Numérico 6D"
      titulo="Grade (eps × min_samples) no Espaço Numérico 6D"
      subtitulo="Transição abrupta exatamente na região do cotovelo k-distance: 3 clusters + 7,0% outliers em ε = 1,20"
      visivel={isVisible(18)}
    >
      <Figura
        src="11_etapa5_dbscan_grid_heatmap_numerico.png"
        alt="Heatmaps da grade DBSCAN Numérico 6D"
        legenda="Sensibilidade de nº de clusters, % de ruído (−1) e Silhouette variando eps (0,60 a 2,20) e min_samples (7 a 50)."
      />
      <div className="cols-3">
        <div className="card soft">
          <h3>eps ≤ 0,90 (Muito Restritivo)</h3>
          <p className="texto compacto">
            Fragmentação em 5–57 micro-clusters e ruído excessivo (11% a 89% dos clientes descartados).
          </p>
        </div>
        <div className="card accent">
          <h3>Selecionado: eps = 1,20 | minPts = 20</h3>
          <p className="texto compacto">
            <strong>3 clusters naturais</strong> (56,0%, 29,0%, 8,0%) + <strong>348 outliers (7,0%)</strong>. Silhouette = <strong>0,146</strong> | CH = 804,5 | Razão = 1,292.
          </p>
        </div>
        <div className="card danger">
          <h3>eps ≥ 1,35 (Colapso Global)</h3>
          <p className="texto compacto">
            Um passo de apenas +0,15 em <code>eps</code> funde 93%–99% da base em <strong>1 único cluster gigante</strong>, restando só outliers extremos.
          </p>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 19: GRADE MISTA GOWER 10D ---------- */
    <SlideBase
      key={19}
      numero={19}
      integrante={4}
      kicker="5. Variação Paramétrica — DBSCAN Misto 10D (Gower)"
      titulo="O Salto Discreto de 0,10 na Distância Mista de Gower"
      subtitulo="Evidência empírica cristalina de conectividade transitiva (Slide 41) sobre atributos categóricos"
      visivel={isVisible(19)}
    >
      <Figura
        src="12_etapa5_dbscan_grid_heatmap_gower.png"
        alt="Heatmaps da grade DBSCAN Misto Gower 10D"
        legenda="Para eps <= 0,10 o DBSCAN separa exatamente os estratos categóricos puros; em eps = 0,12 todos colapsam em 1 único cluster."
      />
      <div className="cols-2">
        <div className="card accent">
          <h3>Por que a fronteira exata está em ε = 0,10?</h3>
          <p className="texto compacto">
            Com 10 variáveis na distância de Gower, divergir em <strong>1 atributo categórico</strong> soma exatamente <code>1/10 = 0,10</code>. Logo, com <code>eps ≤ 0,10</code> só se conectam clientes de <strong>combinação categórica idêntica</strong> (3×3×2×2 = <strong>36 estratos</strong>). Em <code>eps = 0,12</code> (&gt; 0,10), a transitividade liga tudo em <strong>1 único cluster</strong>!
          </p>
        </div>
        <div className="card soft">
          <h3>Melhor Recorte Denso (eps = 0,06 | minPts = 50)</h3>
          <ul className="lista compacta">
            <li>Isola os <strong>18 estratos categóricos mais densos</strong> com altíssima coesão: <strong>Silhouette Gower = 0,5365</strong> e <strong>Razão Inter/Intra = 3,572</strong>.</li>
            <li>Trade-off: marca <strong>36,0%</strong> da base (estratos menos frequentes e extremos numéricos) como ruído (−1).</li>
          </ul>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 20: VISUALIZAÇÃO CLUSTERS VS RUÍDO ---------- */
    <SlideBase
      key={20}
      numero={20}
      integrante={4}
      kicker="5. Resultados e Balanço — DBSCAN"
      titulo="Clusters Densos vs. Pontos de Ruído (−1): Forças e Limites"
      subtitulo="Diferente de nuvens 2D separadas por vazio (Slide 51), dados tabulares exigem leitura cuidadosa"
      visivel={isVisible(20)}
    >
      <Figura
        src="13_etapa5_dbscan_clusters_ruido.png"
        alt="DBSCAN clusters densos vs ruído em Gower e Numérico 6D"
        legenda="Esquerda: 18 estratos densos em Gower (36,0% ruído). Direita: 3 clusters no 6D numérico com 348 outliers (−1) na cauda direita de PC1."
      />
      <div className="takeaway">
        <strong>Balanço do DBSCAN &amp; ponte para o Integrante 5:</strong> Brilha como <strong>detector automático de outliers operacionais (−1)</strong>, mas sofre com alta sensibilidade a <code>ε</code> em bases tabulares. O <strong>Integrante 5</strong> agora compara os 3 algoritmos lado a lado e extrai as regras de perfil.
      </div>
    </SlideBase>,
  ];
}
