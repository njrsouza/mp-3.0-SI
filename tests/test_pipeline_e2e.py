"""Testes ponta a ponta de conformidade da Etapa 8 (anti-vazamento, notebook e pasta apresentacao/)."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pandas as pd

from src.data_prep import PROJECT_ROOT, assert_strictly_unsupervised


def test_all_exported_labels_and_base_align_to_4976():
    base = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "churn_unsupervised_base.csv")
    assert len(base) == 4976
    assert_strictly_unsupervised(base, context="e2e_base")

    for fname in ["labels_kmeans.csv", "labels_kprototypes.csv", "labels_dbscan.csv"]:
        p = PROJECT_ROOT / "data" / "processed" / fname
        assert p.exists(), f"Arquivo ausente: {p}"
        df_l = pd.read_csv(p)
        assert len(df_l) == 4976
        assert int(df_l.isna().sum().sum()) == 0


def test_notebook_executed_cleanly_without_errors():
    nb_path = PROJECT_ROOT / "notebooks" / "miniprojeto3_clustering_churn.ipynb"
    assert nb_path.exists(), "Notebook final não encontrado."
    nb = nbformat.read(nb_path, as_version=4)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 12
    for idx, cell in enumerate(code_cells):
        assert cell.execution_count is not None, f"Célula de código {idx} não foi executada."
        for out in cell.outputs:
            assert out.output_type != "error", f"Erro na célula {idx}: {out.get('evalue')}"


def test_presentation_kit_and_react_pdf_pipeline_are_complete():
    pres_dir = PROJECT_ROOT / "apresentacao"
    assert pres_dir.exists()

    guia = pres_dir / "GUIA_APRESENTACAO.md"
    checklist = pres_dir / "checklist_requisitos_professor.md"
    assert guia.exists()
    assert checklist.exists()

    guia_txt = guia.read_text(encoding="utf-8")
    for i in range(1, 6):
        assert f"Integrante {i}" in guia_txt
        f_int = pres_dir / "resumo_por_integrante" / f"integrante_{i}.md"
        assert f_int.exists(), f"Resumo individual ausente: {f_int}"

    graficos = list((pres_dir / "graficos").glob("*.png"))
    tabelas = list((pres_dir / "tabelas").glob("*.csv"))
    assert len(graficos) >= 22
    assert len(tabelas) >= 18

    for g in graficos:
        assert g.stat().st_size > 10_000, f"Gráfico suspeito/vazio: {g}"

    # Verifica a pasta separada dos slides HTML + React com subpastas distintas
    slides_root = pres_dir / "slides_react"
    geracao_dir = slides_root / "geracao_slides"
    conversao_dir = slides_root / "conversao_pdf"
    assert (geracao_dir / "dist" / "index.html").exists(), "Saída compilada HTML+React ausente."
    assert (conversao_dir / "scripts" / "converter_para_pdf.mjs").exists()

    pdf_final = conversao_dir / "saida" / "Apresentacao_MiniProjeto3_Clustering_SI.pdf"
    assert pdf_final.exists(), "PDF final não encontrado em conversao_pdf/saida/."
    assert pdf_final.stat().st_size > 500_000, "PDF final suspeitamente pequeno."
