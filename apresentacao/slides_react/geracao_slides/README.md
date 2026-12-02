# Pasta 1 — Geração dos Slides (HTML + React + Vite)

Esta pasta contém exclusivamente o **fluxo de geração dos slides** em HTML + React (`1920×1080`, 26 slides divididos entre Integrantes 1 a 5).

## Fluxo Exato de Execução
1. `npm install` — instala React, Vite e fontes locais (`Inter` + `JetBrains Mono`).
2. `npm run graficos` — copia os 22 gráficos oficiais de `apresentacao/graficos/` para `public/graficos/`.
3. `npm run dev` — abre a apresentação interativa no navegador (com **Modo Apresentação** por teclado `←`/`→` e pulo direto por integrante).
4. `npm run build` — gera a saída estática compilada em `dist/index.html`, pronta para ser consumida pela pasta irmã `../conversao_pdf/`.
