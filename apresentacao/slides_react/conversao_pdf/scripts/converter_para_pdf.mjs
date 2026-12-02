// Fluxo isolado de conversão da saída HTML + React (../geracao_slides/dist/index.html)
// para PDF 1920x1080 com auditoria automática de imagens, overflow geométrico e previews visuais.
import { chromium } from 'playwright-core';
import { existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const DIR_SCRIPTS = path.dirname(fileURLToPath(import.meta.url));
const PASTA_CONVERSAO = path.resolve(DIR_SCRIPTS, '..');
const HTML_ENTRADA = path.resolve(PASTA_CONVERSAO, '..', 'geracao_slides', 'dist', 'index.html');
const PASTA_SAIDA = path.join(PASTA_CONVERSAO, 'saida');
const PASTA_AUDITORIA = path.join(PASTA_SAIDA, 'auditoria');
const PDF_FINAL = path.join(PASTA_SAIDA, 'Apresentacao_MiniProjeto3_Clustering_SI.pdf');
const TOTAL_ESPERADO = 26;

if (!existsSync(HTML_ENTRADA)) {
  console.error(
    `Saída HTML+React não encontrada em:\n  ${HTML_ENTRADA}\n` +
      `Execute primeiro o fluxo de geração em ../geracao_slides (npm run build).`
  );
  process.exit(1);
}

const CANDIDATOS_BROWSER = [
  process.env.CHROME_PATH,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
].filter(Boolean);

const navegador = CANDIDATOS_BROWSER.find((p) => existsSync(p));
if (!navegador) {
  console.error('Chrome ou Edge não encontrado. Defina CHROME_PATH com o caminho do executável.');
  process.exit(1);
}

mkdirSync(PASTA_SAIDA, { recursive: true });
mkdirSync(PASTA_AUDITORIA, { recursive: true });

const url = pathToFileURL(HTML_ENTRADA).href;
console.log(`[conversao_pdf] Usando navegador: ${navegador}`);
console.log(`[conversao_pdf] Entrada HTML+React: ${HTML_ENTRADA}`);

const browser = await chromium.launch({
  executablePath: navegador,
  args: ['--allow-file-access-from-files'],
});

try {
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto(url, { waitUntil: 'networkidle' });
  await page.emulateMedia({ media: 'print' });

  await page.evaluate(async () => {
    await document.fonts.ready;
    await Promise.all([...document.images].map((img) => img.decode().catch(() => {})));
  });

  const totalSlides = await page.locator('.slide').count();
  if (totalSlides !== TOTAL_ESPERADO) {
    throw new Error(`Esperados ${TOTAL_ESPERADO} slides, mas encontrados ${totalSlides}.`);
  }

  const imagensQuebradas = await page.evaluate(() =>
    [...document.images]
      .filter((img) => !img.complete || !img.naturalWidth)
      .map((img) => img.getAttribute('src'))
  );
  if (imagensQuebradas.length > 0) {
    throw new Error(`Imagens não carregadas: ${imagensQuebradas.join(', ')}`);
  }

  // Auditoria geométrica rigorosa em todos os 26 slides
  const auditoria = await page.locator('.slide').evaluateAll((slides) =>
    slides.map((slide) => {
      const num = Number(slide.dataset.slide);
      const integrante = Number(slide.dataset.integrante);
      const sRect = slide.getBoundingClientRect();
      const footer = slide.querySelector('footer');
      const limiteInferior = footer ? footer.getBoundingClientRect().top : sRect.bottom - 16;
      const limiteDireito = sRect.right - 20;

      const alvos = footer
        ? slide.querySelectorAll('.corpo > *, .corpo .card, .corpo img, .corpo table, .corpo .regra-item, .corpo .takeaway')
        : slide.querySelectorAll('.capa-agenda, .agenda-item, .capa-meta');

      const problemas = [];
      for (const el of alvos) {
        const r = el.getBoundingClientRect();
        if (r.width === 0 || r.height === 0) continue;
        if (r.bottom > limiteInferior + 2.5) {
          problemas.push({
            tipo: 'overflow_inferior',
            excesso_px: Math.round(r.bottom - limiteInferior),
            amostra: (el.textContent || el.getAttribute('src') || el.className).trim().slice(0, 70),
          });
        }
        if (r.right > limiteDireito + 2.5) {
          problemas.push({
            tipo: 'overflow_direito',
            excesso_px: Math.round(r.right - limiteDireito),
            amostra: (el.textContent || el.getAttribute('src') || el.className).trim().slice(0, 70),
          });
        }
      }

      // Verifica se algum card tem texto interno vazando além da borda do próprio card
      for (const card of slide.querySelectorAll('.card')) {
        if (card.scrollHeight > card.clientHeight + 4) {
          problemas.push({
            tipo: 'card_scroll_vertical',
            excesso_px: Math.round(card.scrollHeight - card.clientHeight),
            amostra: (card.querySelector('h3')?.textContent || card.textContent || '').trim().slice(0, 70),
          });
        }
      }

      return {
        slide: num,
        integrante,
        largura: Math.round(sRect.width),
        altura: Math.round(sRect.height),
        problemas,
      };
    })
  );

  writeFileSync(
    path.join(PASTA_AUDITORIA, 'layout_report.json'),
    JSON.stringify({ totalSlides, auditoria }, null, 2),
    'utf8'
  );

  // Captura screenshots dos 26 slides para inspeção visual
  const slideLocators = page.locator('.slide');
  for (let i = 0; i < totalSlides; i++) {
    const numStr = String(i + 1).padStart(2, '0');
    await slideLocators.nth(i).screenshot({
      path: path.join(PASTA_AUDITORIA, `slide_${numStr}.png`),
    });
  }

  const comProblema = auditoria.filter((s) => s.problemas.length > 0);
  if (comProblema.length > 0) {
    console.error('[conversao_pdf] PROBLEMAS DE LAYOUT DETECTADOS:');
    console.error(JSON.stringify(comProblema, null, 2));
    process.exit(2);
  }

  // Gera PDF vetorial 1920x1080 final
  await page.pdf({
    path: PDF_FINAL,
    width: '1920px',
    height: '1080px',
    printBackground: true,
    preferCSSPageSize: true,
    margin: { top: 0, right: 0, bottom: 0, left: 0 },
  });

  const tamanhoMB = (statSync(PDF_FINAL).size / (1024 * 1024)).toFixed(2);
  console.log(`[conversao_pdf] SUCESSO! ${totalSlides} slides auditados (0 overflows) -> ${PDF_FINAL} (${tamanhoMB} MB)`);
} finally {
  await browser.close();
}
