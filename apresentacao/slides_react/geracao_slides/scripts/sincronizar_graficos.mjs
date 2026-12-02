// Sincroniza os 22 gráficos oficiais de apresentacao/graficos/ para public/graficos/
import { copyFileSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const DIR_ATUAL = path.dirname(fileURLToPath(import.meta.url));
const RAIZ_GERACAO = path.resolve(DIR_ATUAL, '..');
const ORIGEM = path.resolve(RAIZ_GERACAO, '..', '..', 'graficos');
const DESTINO = path.join(RAIZ_GERACAO, 'public', 'graficos');

if (!existsSync(ORIGEM)) {
  console.error(`Pasta de gráficos de origem não encontrada: ${ORIGEM}`);
  process.exit(1);
}

mkdirSync(DESTINO, { recursive: true });
const pngs = readdirSync(ORIGEM).filter((f) => f.toLowerCase().endsWith('.png')).sort();

for (const arq of pngs) {
  copyFileSync(path.join(ORIGEM, arq), path.join(DESTINO, arq));
}

console.log(`[sincronizar_graficos] ${pngs.length} gráficos copiados para ${DESTINO}`);
