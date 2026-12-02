# Apresentação em HTML + React e Conversão para PDF (Mini-Projeto 3)

Todos os artefatos dos slides estão isolados nesta pasta (`apresentacao/slides_react/`), separados em **duas pastas com responsabilidades totalmente independentes**:

```text
apresentacao/slides_react/
├── geracao_slides/     # 1. Fluxo exato de geração dos slides (HTML + React + Vite)
└── conversao_pdf/      # 2. Fluxo isolado de conversão da saída compilada para PDF (Playwright + Chrome/Edge)
```

---

## Pasta 1 — `geracao_slides/` (Geração dos Slides em HTML + React)

Responsável por todo o código-fonte visual da apresentação (**26 slides em formato 16:9 `1920×1080`**, divididos entre **Integrante 1** a **Integrante 5** com identificação visual de cor e badge):

- `scripts/sincronizar_graficos.mjs`: sincroniza os 22 gráficos oficiais de `apresentacao/graficos/` para `public/graficos/`.
- `src/componentes/SlideBase.jsx`: estrutura padrão (faixa lateral por integrante, cabeçalho, badge do integrante e rodapé numerado).
- `src/slides/bloco1_integrante1.jsx` até `bloco5_integrante5.jsx`: conteúdo dos 26 slides fiel aos números reais e gráficos do projeto.
- `src/slides/index.jsx`: visualização interativa no navegador (**Modo Apresentação** com setas `←`/`→` e filtro por integrante, além de **Modo Grade/Impressão**).
- `dist/`: saída estática compilada (`index.html` + CSS + JS + fontes + gráficos) consumida pela Pasta 2.

### Comandos (dentro de `geracao_slides/`)
```powershell
cd apresentacao\slides_react\geracao_slides
npm install
npm run dev     # Visualizar/apresentar interativamente no navegador
npm run build   # Gerar saída final HTML+React em dist/
```

---

## Pasta 2 — `conversao_pdf/` (Conversão da Saída Final para PDF)

Responsável exclusivamente por pegar a saída compilada em `../geracao_slides/dist/index.html`, auditar automaticamente **100% das imagens e overflow geométrico** nos 26 slides usando Chrome/Edge headless (`playwright-core`) e gerar o PDF final widescreen (`1920×1080`):

- `scripts/converter_para_pdf.mjs`: abre `../geracao_slides/dist/index.html`, valida que nenhum texto/tabela/gráfico invade o rodapé ou sai do slide, gera previews de auditoria e grava o PDF final.
- `saida/Apresentacao_MiniProjeto3_Clustering_SI.pdf`: **PDF final pronto para entrega e apresentação**.

### Comandos (dentro de `conversao_pdf/`)
```powershell
cd apresentacao\slides_react\conversao_pdf
npm install
npm run converter
```
