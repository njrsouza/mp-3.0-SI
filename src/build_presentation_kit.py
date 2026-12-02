"""Etapa 8: Organiza e sincroniza os gráficos e tabelas na pasta `apresentacao/`.

Importante: NÃO gera arquivos .pptx nem .pdf (conforme solicitação do usuário);
fornece todos os insumos visuais, tabulares e documentais prontos para a criação
da apresentação pela equipe de 5 integrantes.
"""

from __future__ import annotations

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_FIGURES = PROJECT_ROOT / "reports" / "figures"
REPORTS_TABLES = PROJECT_ROOT / "reports" / "tables"
PRES_DIR = PROJECT_ROOT / "apresentacao"

# Mapeamento sequencial (ordem lógica dos slides -> gráfico fonte)
FIGURE_MAPPING: list[tuple[str, str]] = [
    ("01_etapa1_escalas_antes_depois.png", "etapa1_escalas_antes_depois.png"),
    ("02_etapa1_correlacao_chamados.png", "etapa1_correlacao_chamados.png"),
    ("03_etapa2_validacao_metricas_sintetico.png", "etapa2_validacao_metricas_sintetico.png"),
    ("04_etapa3_kmeans_5metricas.png", "etapa3_kmeans_5metricas.png"),
    ("05_etapa3_kmeans_variacao_parametrica.png", "etapa3_kmeans_variacao_parametrica.png"),
    ("06_etapa3_kmeans_pca_clusters.png", "etapa3_kmeans_pca_clusters.png"),
    ("07_etapa4_kprototypes_5metricas.png", "etapa4_kprototypes_5metricas.png"),
    ("08_etapa4_kprototypes_variacao_gamma.png", "etapa4_kprototypes_variacao_gamma.png"),
    ("09_etapa4_kprototypes_pca_clusters.png", "etapa4_kprototypes_pca_clusters.png"),
    ("10_etapa5_dbscan_kdistance.png", "etapa5_dbscan_kdistance.png"),
    ("11_etapa5_dbscan_grid_heatmap_numerico.png", "etapa5_dbscan_grid_heatmap_numerico.png"),
    ("12_etapa5_dbscan_grid_heatmap_gower.png", "etapa5_dbscan_grid_heatmap_gower.png"),
    ("13_etapa5_dbscan_clusters_ruido.png", "etapa5_dbscan_clusters_ruido.png"),
    ("14_etapa6_comparacao_algoritmos.png", "etapa6_comparacao_algoritmos.png"),
    ("15_etapa6_boxplots_kprototypes.png", "etapa6_boxplots_kprototypes.png"),
    ("16_etapa6_heatmap_perfis_kprototypes.png", "etapa6_heatmap_perfis_kprototypes.png"),
    ("17_etapa6_boxplots_kmeans.png", "etapa6_boxplots_kmeans.png"),
    ("18_etapa6_dbscan_ruido_vs_denso.png", "etapa6_dbscan_ruido_vs_denso.png"),
    ("19_etapa7_poda_fidelidade_vs_folhas.png", "etapa7_poda_fidelidade_vs_folhas.png"),
    ("20_etapa7_arvore_kprototypes.png", "etapa7_arvore_kprototypes.png"),
    ("21_etapa7_arvore_kmeans.png", "etapa7_arvore_kmeans.png"),
    ("22_etapa7_importancia_variaveis.png", "etapa7_importancia_variaveis.png"),
]

TABLE_MAPPING: list[tuple[str, str]] = [
    ("01_estatisticas_numericas_etapa1.csv", "etapa1_estatisticas_numericas.csv"),
    ("02_distribuicao_categoricas_etapa1.csv", "etapa1_distribuicao_categoricas.csv"),
    ("03_validacao_sintetica_5metricas.csv", "etapa2_validacao_sintetica.csv"),
    ("04_kmeans_metricas_numericas.csv", "etapa3_kmeans_metricas_numericas.csv"),
    ("05_kmeans_sensibilidade_inicializacao.csv", "etapa3_kmeans_sensibilidade_inicializacao.csv"),
    ("06_kprototypes_metricas_padrao.csv", "etapa4_kprototypes_metricas_padrao.csv"),
    ("07_kprototypes_variacao_gamma.csv", "etapa4_kprototypes_variacao_gamma.csv"),
    ("08_kprototypes_inicializacao_cao_huang.csv", "etapa4_kprototypes_inicializacao_cao_huang.csv"),
    ("09_dbscan_grade_numerica.csv", "etapa5_dbscan_grade_numerica.csv"),
    ("10_dbscan_grade_mista_gower.csv", "etapa5_dbscan_grade_mista_gower.csv"),
    ("11_comparacao_consolidada_algoritmos.csv", "etapa6_comparacao_algoritmos.csv"),
    ("12_concordancia_ari.csv", "etapa6_concordancia_ari.csv"),
    ("13_perfil_clusters_kprototypes.csv", "etapa6_perfil_kprototypes.csv"),
    ("14_perfil_clusters_kmeans.csv", "etapa6_perfil_kmeans.csv"),
    ("15_perfil_dbscan_outliers_6d.csv", "etapa6_perfil_dbscan_outliers_6d.csv"),
    ("16_regras_arvore_kprototypes.csv", "etapa7_regras_kprototypes.csv"),
    ("17_regras_arvore_kmeans.csv", "etapa7_regras_kmeans.csv"),
    ("18_regras_arvore_dbscan_outliers_6d.csv", "etapa7_regras_dbscan_outliers_6d.csv"),
]


def sync_presentation_assets() -> dict[str, int]:
    """Copia todos os gráficos e tabelas numerados para `apresentacao/`."""
    fig_out = PRES_DIR / "graficos"
    tab_out = PRES_DIR / "tabelas"
    resumo_out = PRES_DIR / "resumo_por_integrante"
    fig_out.mkdir(parents=True, exist_ok=True)
    tab_out.mkdir(parents=True, exist_ok=True)
    resumo_out.mkdir(parents=True, exist_ok=True)

    copied_figs = 0
    for dst_name, src_name in FIGURE_MAPPING:
        src = REPORTS_FIGURES / src_name
        if not src.exists():
            raise FileNotFoundError(f"Figura esperada não encontrada: {src}")
        shutil.copy2(src, fig_out / dst_name)
        copied_figs += 1

    copied_tabs = 0
    for dst_name, src_name in TABLE_MAPPING:
        src = REPORTS_TABLES / src_name
        if not src.exists():
            raise FileNotFoundError(f"Tabela esperada não encontrada: {src}")
        shutil.copy2(src, tab_out / dst_name)
        copied_tabs += 1

    return {"figures_copied": copied_figs, "tables_copied": copied_tabs}


if __name__ == "__main__":
    stats = sync_presentation_assets()
    print(f"Insumos sincronizados em {PRES_DIR}: {stats}")
