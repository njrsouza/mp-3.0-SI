# Pasta 2 — Conversão da Saída Final para PDF

Esta pasta contém exclusivamente o **fluxo de conversão** da saída compilada HTML + React (`../geracao_slides/dist/index.html`) para o PDF final em alta resolução (`1920×1080`), usando `playwright-core` + Chrome/Edge instalado no sistema.

## Fluxo Exato de Execução
1. Garanta que `../geracao_slides/dist/index.html` foi gerado (`npm run build` em `../geracao_slides`).
2. Instale a dependência isolada desta pasta:
   ```powershell
   npm install
   ```
3. Execute a conversão e auditoria geométrica automática:
   ```powershell
   npm run converter
   ```
4. Saídas produzidas:
   - `saida/Apresentacao_MiniProjeto3_Clustering_SI.pdf` — **PDF final (26 slides, 1920×1080)**.
   - `saida/auditoria/layout_report.json` e `saida/auditoria/slide_01.png`..`slide_26.png` — evidências de auditoria de layout (ignoradas no Git para manter o repositório leve).
