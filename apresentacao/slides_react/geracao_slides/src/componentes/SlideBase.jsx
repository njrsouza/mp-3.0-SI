import React from 'react';

export const TOTAL_SLIDES = 26;

export const INFO_INTEGRANTES = {
  1: { nome: 'Integrante 1', bloco: 'Base, Pré-processamento & Métricas', cor: '#1d5fa7', slides: 'Slides 1–6' },
  2: { nome: 'Integrante 2', bloco: 'Algoritmo 1: K-Means', cor: '#0e7490', slides: 'Slides 7–11' },
  3: { nome: 'Integrante 3', bloco: 'Algoritmo 2: K-Prototypes', cor: '#1e7e56', slides: 'Slides 12–16' },
  4: { nome: 'Integrante 4', bloco: 'Algoritmo 3: DBSCAN', cor: '#c85a17', slides: 'Slides 17–20' },
  5: { nome: 'Integrante 5', bloco: 'Comparação, Perfis & Árvore de Decisão', cor: '#a6192e', slides: 'Slides 21–26' },
};

export function SlideBase({
  numero,
  integrante,
  kicker,
  titulo,
  subtitulo,
  visivel = true,
  children,
}) {
  const info = INFO_INTEGRANTES[integrante];
  return (
    <section
      className={`slide int-${integrante} ${visivel ? '' : 'oculto-tela'}`}
      data-slide={numero}
      data-integrante={integrante}
      style={visivel ? undefined : { display: 'none' }}
    >
      <header className="cabecalho">
        <div className="cabecalho-topo">
          <p className="kicker">{kicker}</p>
          <span className="badge-integrante">
            {info.nome} • {info.bloco}
          </span>
        </div>
        <h1 className="titulo">{titulo}</h1>
        {subtitulo && <p className="subtitulo">{subtitulo}</p>}
      </header>

      <div className="corpo">{children}</div>

      <footer className="rodape">
        <span>Sistemas Inteligentes — CIn | UFPE • Mini-Projeto 3 (Clustering Não-Supervisionado)</span>
        <span className="rodape-centro">{info.nome}</span>
        <span className="rodape-num">
          Slide {String(numero).padStart(2, '0')} / {TOTAL_SLIDES}
        </span>
      </footer>
    </section>
  );
}

export function Figura({ src, alt, legenda, maxHeight }) {
  return (
    <div className="figura-box">
      <img
        src={`./graficos/${src}`}
        alt={alt}
        style={maxHeight ? { maxHeight } : undefined}
      />
      {legenda && <div className="figura-legenda">{legenda}</div>}
    </div>
  );
}
