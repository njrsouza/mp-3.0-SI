import React from 'react';
import { Figura, SlideBase } from '../componentes/SlideBase.jsx';

export function slidesIntegrante3(isVisible) {
  return [
    /* ---------- SLIDE 12: CONCEITO K-PROTOTYPES ---------- */
    <SlideBase
      key={12}
      numero={12}
      integrante={3}
      kicker="4. Algoritmo 2 — K-Prototypes"
      titulo="K-Prototypes: Unindo K-Means e K-Modes para Dados Mistos"
      subtitulo="Extensão nativa para bases com atributos numéricos e categóricos (Slides 30–37 da aula)"
      visivel={isVisible(12)}
    >
      <div className="formula">
        d(x, y) = d₁(x_num, y_num) + γ · d₂(x_cat, y_cat)
      </div>

      <div className="cols-3" style={{ flex: 1 }}>
        <div className="card soft">
          <h3>Parte Numérica — d₁ (K-Means)</h3>
          <ul className="lista compacta">
            <li>Distância <strong>Euclidiana quadrática</strong> sobre as <strong>6 numéricas padronizadas</strong> (média 0, DP 1).</li>
            <li>O protótipo numérico de cada cluster é a <strong>média</strong> dos clientes.</li>
          </ul>
        </div>

        <div className="card soft">
          <h3>Parte Categórica — d₂ (K-Modes)</h3>
          <ul className="lista compacta">
            <li><strong>Simple Matching:</strong> soma <code>0</code> se categorias são iguais e <code>1</code> se diferentes.</li>
            <li>Atua nas <strong>4 categóricas nativas</strong>: <code>tipo_contrato</code>, <code>forma_pagamento</code>, <code>fibra_optica</code> e <code>debito_automatico</code> (protótipo = <strong>moda</strong>).</li>
          </ul>
        </div>

        <div className="card accent">
          <h3>Peso γ — Parâmetro gamma</h3>
          <ul className="lista compacta">
            <li>Controla o equilíbrio entre parte numérica e categórica (Huang, 1997).</li>
            <li><strong>γ pequeno:</strong> favorece numéricas.</li>
            <li><strong>γ grande:</strong> favorece categóricas.</li>
            <li>Padrão <code>kmodes</code>: <code>0,5</code> | Heurística Slide 35 (média dos DPs): <code>1,0</code>.</li>
          </ul>
        </div>
      </div>

      <div className="takeaway">
        <strong>Decisão de modelagem:</strong> Tratar <code>fibra_optica</code> e <code>debito_automatico</code> como categorias nativas (<code>Sim</code>/<code>Não</code>) evita centróides artificiais (como “0,63 de fibra”) e permite calibrar γ de forma objetiva.
      </div>
    </SlideBase>,

    /* ---------- SLIDE 13: ESCOLHA DE K NO K-PROTOTYPES ---------- */
    <SlideBase
      key={13}
      numero={13}
      integrante={3}
      kicker="4. Escolha de k — K-Prototypes"
      titulo="Escolha de k pelas 5 Métricas: Maioria Direta em k = 5"
      subtitulo="Ao considerar atributos categóricos, emergem 5 grupos naturais (contra apenas 2 no K-Means)"
      visivel={isVisible(13)}
    >
      <div className="cols-2-chart-lg">
        <Figura
          src="07_etapa4_kprototypes_5metricas.png"
          alt="Painel das 5 métricas para K-Prototypes"
          legenda="Elbow no custo nativo do K-Prototypes, Silhouette na distância mista de Gower e CH/DB/BIC na base mista."
        />
        <div className="pilha">
          <div className="card soft">
            <h3>Votação (Mista Padrão)</h3>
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
                  <td>Elbow (Custo Misto)</td>
                  <td className="num">k = 5</td>
                  <td className="num">19.017</td>
                </tr>
                <tr className="destaque">
                  <td>Davies-Bouldin</td>
                  <td className="num">k = 5</td>
                  <td className="num">1,711</td>
                </tr>
                <tr>
                  <td>Silhouette (Gower)</td>
                  <td className="num">k = 3</td>
                  <td className="num">0,1777</td>
                </tr>
                <tr>
                  <td>Calinski-Harabasz</td>
                  <td className="num">k = 2</td>
                  <td className="num">1.387,0</td>
                </tr>
                <tr>
                  <td>BIC (Mazzanti)</td>
                  <td className="num">k = 10</td>
                  <td className="num">−123.380</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div className="card ok">
            <h3>Maioria Direta (sem empate)</h3>
            <p className="texto compacto">
              <strong>k = 5 vence com 2/5 votos</strong>. Na visão incremental alternativa (roxo), ocorre empate entre <code>k = 2</code> e <code>k = 7</code> (desempate em k=2 pela Silhouette Gower = 0,272).
            </p>
          </div>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 14: ESTUDO PARAMÉTRICO DE GAMMA ---------- */
    <SlideBase
      key={14}
      numero={14}
      integrante={3}
      kicker="4. Variação Paramétrica — K-Prototypes"
      titulo="Calibração de γ (gamma): Cruzamento Exato em γ = 1,50"
      subtitulo="Validação empírica de Huang (1997) e Slides 35–36 variando γ de 0,10 até 3,00 em k = 5"
      visivel={isVisible(14)}
    >
      <div style={{ flex: 1.25, minHeight: 0, display: 'flex' }}>
        <Figura
          src="08_etapa4_kprototypes_variacao_gamma.png"
          alt="Trade-off de gamma e Cao vs Huang"
          legenda="Esquerda: R² numérico cai enquanto V de Cramér sobe — cruzando exatamente em γ = 1,50. Centro: Gower. Direita: Cao vs. Huang."
        />
      </div>

      <div className="cols-2-wide-left" style={{ flex: 0.72 }}>
        <div className="card soft" style={{ padding: '14px 20px' }}>
          <table className="tabela compacta">
            <thead>
              <tr>
                <th className="num">γ</th>
                <th className="num">R² Num.</th>
                <th className="num">V Cramér</th>
                <th className="num">Sil. Gower</th>
                <th className="num">Inter/Intra</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="num">0,10</td>
                <td className="num">0,499</td>
                <td className="num">0,232</td>
                <td className="num">0,0738</td>
                <td className="num">1,290</td>
              </tr>
              <tr>
                <td className="num">0,50 (padrão)</td>
                <td className="num">0,497</td>
                <td className="num">0,248</td>
                <td className="num">0,0872</td>
                <td className="num">1,316</td>
              </tr>
              <tr>
                <td className="num">1,00 (aula)</td>
                <td className="num">0,457</td>
                <td className="num">0,365</td>
                <td className="num">0,0909</td>
                <td className="num">1,386</td>
              </tr>
              <tr className="destaque">
                <td className="num">1,50 (escolhido)</td>
                <td className="num">0,431</td>
                <td className="num">0,432</td>
                <td className="num">0,1141</td>
                <td className="num">1,448</td>
              </tr>
              <tr>
                <td className="num">3,00</td>
                <td className="num">0,351</td>
                <td className="num">0,556</td>
                <td className="num">0,2040</td>
                <td className="num">1,600</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="card accent" style={{ justifyContent: 'center' }}>
          <h3>Por que selecionamos γ = 1,50?</h3>
          <p className="texto compacto">
            É o ponto exato de <strong>equilíbrio 50/50</strong> entre variáveis numéricas (<code>R² = 0,431</code>) e categóricas (<code>V = 0,432</code>), elevando a Silhouette Gower em <strong>+31%</strong> sobre o padrão <code>0,50</code> sem sacrificar a estrutura numérica.
          </p>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 15: INICIALIZAÇÃO CAO VS HUANG + INTRA/INTER ---------- */
    <SlideBase
      key={15}
      numero={15}
      integrante={3}
      kicker="4. Robustez e Dispersão — K-Prototypes"
      titulo="Inicialização Cao vs. Huang e Qualidade Intra/Inter-Cluster"
      subtitulo="Múltiplas inicializações garantem estabilidade e forte redução da distância intra-cluster mista"
      visivel={isVisible(15)}
    >
      <div className="kpi-row">
        <div className="kpi">
          <div className="kpi-label">Intra-cluster (Gower)</div>
          <div className="kpi-val">0,2437</div>
          <div className="kpi-sub">−22% vs. K-Means (0,3124)</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Inter-cluster (Gower)</div>
          <div className="kpi-val">0,3529</div>
          <div className="kpi-sub">clusters mistos bem separados</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Razão Inter / Intra</div>
          <div className="kpi-val">1,448</div>
          <div className="kpi-sub">vs. 1,135 no K-Means</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Força Fibra Óptica</div>
          <div className="kpi-val">0,909</div>
          <div className="kpi-sub">V de Cramér (máx. = 1,0)</div>
        </div>
      </div>

      <div className="cols-2">
        <div className="card soft">
          <h3>Estabilidade: Cao vs. Huang (5 sementes, n_init = 1)</h3>
          <table className="tabela">
            <thead>
              <tr>
                <th>Método</th>
                <th className="num">γ</th>
                <th className="num">Custo Médio</th>
                <th className="num">Sil. Gower</th>
                <th className="num">ARI Médio</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><code>Cao</code></td>
                <td className="num">0,5</td>
                <td className="num">19.258,7</td>
                <td className="num">0,0785</td>
                <td className="num">0,545</td>
              </tr>
              <tr>
                <td><code>Cao</code></td>
                <td className="num">1,0</td>
                <td className="num">23.227,0</td>
                <td className="num">0,0826</td>
                <td className="num">0,554</td>
              </tr>
              <tr className="destaque">
                <td><code>Huang</code></td>
                <td className="num">0,5</td>
                <td className="num">19.162,1</td>
                <td className="num">0,0803</td>
                <td className="num">0,722</td>
              </tr>
              <tr>
                <td><code>Huang</code></td>
                <td className="num">1,0</td>
                <td className="num">23.049,8</td>
                <td className="num">0,0913</td>
                <td className="num">0,562</td>
              </tr>
            </tbody>
          </table>
          <p className="texto compacto" style={{ marginTop: 12 }}>
            Assim como no K-Means, <code>n_init = 1</code> apresenta variação moderada entre sementes, justificando <code>n_init &gt;= 5</code> no ajuste final.
          </p>
        </div>

        <div className="card">
          <h3>Separação por Variável Categórica (k = 5, γ = 1,50)</h3>
          <table className="tabela">
            <thead>
              <tr>
                <th>Variável Categórica / Binária</th>
                <th className="num">V de Cramér</th>
                <th>Papel nos Clusters</th>
              </tr>
            </thead>
            <tbody>
              <tr className="destaque">
                <td><code>fibra_optica</code></td>
                <td className="num">0,9089</td>
                <td>Principal divisor de produto</td>
              </tr>
              <tr>
                <td><code>debito_automatico</code></td>
                <td className="num">0,3475</td>
                <td>Separa perfil fidelizado (C2)</td>
              </tr>
              <tr>
                <td><code>tipo_contrato</code></td>
                <td className="num">0,2608</td>
                <td>Mensal (C1) vs. Anual/Bienal (C2)</td>
              </tr>
              <tr>
                <td><code>forma_pagamento</code></td>
                <td className="num">0,2119</td>
                <td>Boleto (C1/C3/C5) vs. Cartão (C2/C4)</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </SlideBase>,

    /* ---------- SLIDE 16: VISÃO DOS 5 CLUSTERS K-PROTOTYPES ---------- */
    <SlideBase
      key={16}
      numero={16}
      integrante={3}
      kicker="4. Resultados — K-Prototypes (k = 5, γ = 1,50)"
      titulo="5 Clusters Balanceados Combinando Produto, Contrato e Suporte"
      subtitulo="Nenhuma distorção de tamanho (15,4% a 25,5% cada) e separação visual cristalina"
      visivel={isVisible(16)}
    >
      <Figura
        src="09_etapa4_kprototypes_pca_clusters.png"
        alt="Projeção PCA e composição categórica do K-Prototypes"
        legenda="Esquerda: PCA 2D da base mista. Centro: Tipo de contrato (%). Direita: Presença de Fibra Óptica e Débito Automático (%)."
      />
      <div className="takeaway">
        <strong>Ponte para o Integrante 4:</strong> K-Means e K-Prototypes alocam 100% dos clientes em clusters — inclusive extremos. O <strong>Integrante 4</strong> traz agora o <strong>DBSCAN</strong>, baseado em densidade, capaz de isolar outliers automaticamente.
      </div>
    </SlideBase>,
  ];
}
