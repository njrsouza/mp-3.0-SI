import React, { useEffect, useMemo, useState } from 'react';
import { INFO_INTEGRANTES, TOTAL_SLIDES } from '../componentes/SlideBase.jsx';
import { slidesIntegrante1 } from './bloco1_integrante1.jsx';
import { slidesIntegrante2 } from './bloco2_integrante2.jsx';
import { slidesIntegrante3 } from './bloco3_integrante3.jsx';
import { slidesIntegrante4 } from './bloco4_integrante4.jsx';
import { slidesIntegrante5 } from './bloco5_integrante5.jsx';

const SLIDE_INICIAL_POR_INTEGRANTE = { 1: 1, 2: 7, 3: 12, 4: 17, 5: 21 };

export function Apresentacao() {
  const [modoUnico, setModoUnico] = useState(false);
  const [slideAtual, setSlideAtual] = useState(1);

  // Ajusta automaticamente a escala do slide na tela para caber na janela (na impressão usa zoom: 1)
  useEffect(() => {
    const ajustarEscala = () => {
      const margemX = 48;
      const margemY = modoUnico ? 96 : 120;
      const escX = (window.innerWidth - margemX) / 1920;
      const escY = modoUnico ? (window.innerHeight - margemY) / 1080 : escX;
      const escala = Math.max(0.25, Math.min(1, escX, escY));
      document.documentElement.style.setProperty('--escala', String(escala));
    };
    ajustarEscala();
    window.addEventListener('resize', ajustarEscala);
    return () => window.removeEventListener('resize', ajustarEscala);
  }, [modoUnico]);

  // Navegação por teclado no Modo Apresentação (← / → / Espaço / Home / End)
  useEffect(() => {
    const onKeyDown = (e) => {
      if (!modoUnico) return;
      if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {
        e.preventDefault();
        setSlideAtual((s) => Math.min(TOTAL_SLIDES, s + 1));
      } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
        e.preventDefault();
        setSlideAtual((s) => Math.max(1, s - 1));
      } else if (e.key === 'Home') {
        setSlideAtual(1);
      } else if (e.key === 'End') {
        setSlideAtual(TOTAL_SLIDES);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [modoUnico]);

  const isVisible = (num) => !modoUnico || slideAtual === num;

  const slides = useMemo(
    () => [
      ...slidesIntegrante1(isVisible),
      ...slidesIntegrante2(isVisible),
      ...slidesIntegrante3(isVisible),
      ...slidesIntegrante4(isVisible),
      ...slidesIntegrante5(isVisible),
    ],
    [modoUnico, slideAtual]
  );

  const pularParaIntegrante = (n) => {
    const alvo = SLIDE_INICIAL_POR_INTEGRANTE[n];
    setSlideAtual(alvo);
    if (!modoUnico) {
      const el = document.querySelector(`[data-slide="${alvo}"]`);
      el?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  return (
    <>
      <nav className="toolbar-web" aria-label="Controles da apresentação">
        <div className="toolbar-grupo">
          <strong>MP3 — Clustering (CIn/UFPE)</strong>
          <button
            type="button"
            className={`toolbar-btn ${!modoUnico ? 'ativo' : ''}`}
            onClick={() => setModoUnico(false)}
          >
            Todos os Slides (Lista)
          </button>
          <button
            type="button"
            className={`toolbar-btn ${modoUnico ? 'ativo' : ''}`}
            onClick={() => setModoUnico(true)}
          >
            Modo Apresentação (← / →)
          </button>
        </div>

        <div className="toolbar-grupo">
          {[1, 2, 3, 4, 5].map((n) => (
            <button
              key={n}
              type="button"
              className="toolbar-btn"
              style={{ borderColor: INFO_INTEGRANTES[n].cor }}
              onClick={() => pularParaIntegrante(n)}
            >
              Int. {n}
            </button>
          ))}
        </div>

        <div className="toolbar-grupo">
          {modoUnico && (
            <>
              <button
                type="button"
                className="toolbar-btn"
                onClick={() => setSlideAtual((s) => Math.max(1, s - 1))}
              >
                ← Anterior
              </button>
              <span className="toolbar-status">
                {String(slideAtual).padStart(2, '0')} / {TOTAL_SLIDES}
              </span>
              <button
                type="button"
                className="toolbar-btn"
                onClick={() => setSlideAtual((s) => Math.min(TOTAL_SLIDES, s + 1))}
              >
                Próximo →
              </button>
            </>
          )}
          <button type="button" className="toolbar-btn" onClick={() => window.print()}>
            Imprimir / PDF
          </button>
        </div>
      </nav>

      <main className={`deck ${modoUnico ? 'modo-unico' : ''}`}>{slides}</main>
    </>
  );
}
