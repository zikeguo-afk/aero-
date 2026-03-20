from __future__ import annotations

from pathlib import Path

from aero_agents.builder import build_indexes
from aero_agents.features import FeatureExtractor
from aero_agents.pipeline import AeroAgentPipeline, save_report


def test_feature_extractor_dimension_and_normalization() -> None:
    from PIL import Image
    import numpy as np

    ext = FeatureExtractor(backend="simple", seed=7)
    img = Image.fromarray(np.full((32, 32, 3), 127, dtype=np.uint8))
    vec = ext.embed_image(img)

    assert vec.shape == (ext.dimension,)
    # Simple backend returns l2-normalized vectors for non-degenerate inputs.
    norm = float((vec**2).sum() ** 0.5)
    assert abs(norm - 1.0) < 1e-5


def test_end_to_end_three_queries(synthetic_raw_data: Path, tmp_path: Path) -> None:
    raw = synthetic_raw_data / "raw"
    index_dir = tmp_path / "index"

    build_indexes(raw_dir=raw, index_dir=index_dir, backend="simple", seed=42)
    pipeline = AeroAgentPipeline.from_index_dir(index_dir=index_dir, backend_override="simple")

    queries = sorted((synthetic_raw_data / "queries").glob("*.png"))
    assert len(queries) >= 3

    for query in queries[:3]:
        report = pipeline.run(sketch_path=query, prompt="futuristic aerodynamic concept", topk=5)
        payload = report.to_dict()

        assert "run_id" in payload
        assert "input" in payload
        assert "styling" in payload
        assert "cad_retrieval" in payload
        assert "simulation" in payload
        assert "meshing_plan" in payload
        assert "limits" in payload

        drag_ids = set(pipeline.design_table.keys())
        for item in report.cad_retrieval.topk:
            assert item.design_id in drag_ids


def test_fallback_without_style_and_stable_results(synthetic_raw_data: Path, tmp_path: Path) -> None:
    raw = synthetic_raw_data / "raw"
    # Remove optional style zips to verify graceful fallback behavior.
    (raw / "styled_images_Isometric.zip").unlink()
    (raw / "styled_images_Side.zip").unlink()

    index_dir = tmp_path / "index"
    build_indexes(raw_dir=raw, index_dir=index_dir, backend="simple", seed=123)

    pipeline = AeroAgentPipeline.from_index_dir(index_dir=index_dir, backend_override="simple")
    query = sorted((synthetic_raw_data / "queries").glob("*.png"))[0]

    r1 = pipeline.run(sketch_path=query, prompt="aggressive sports concept", topk=5, run_id="stable-1")
    r2 = pipeline.run(sketch_path=query, prompt="aggressive sports concept", topk=5, run_id="stable-2")

    assert r1.styling.status == "fallback_to_sketch_references"
    ids1 = [x.design_id for x in r1.cad_retrieval.topk]
    ids2 = [x.design_id for x in r2.cad_retrieval.topk]
    assert ids1 == ids2

    scores1 = [round(x.score, 8) for x in r1.cad_retrieval.topk]
    scores2 = [round(x.score, 8) for x in r2.cad_retrieval.topk]
    assert scores1 == scores2


def test_save_report_generates_html_with_input_image(synthetic_raw_data: Path, tmp_path: Path) -> None:
    raw = synthetic_raw_data / "raw"
    index_dir = tmp_path / "index"
    out_json = tmp_path / "out" / "report.json"
    out_html = tmp_path / "out" / "report.html"

    build_indexes(raw_dir=raw, index_dir=index_dir, backend="simple", seed=42)
    pipeline = AeroAgentPipeline.from_index_dir(index_dir=index_dir, backend_override="simple")
    query = sorted((synthetic_raw_data / "queries").glob("*.png"))[0]

    report = pipeline.run(sketch_path=query, prompt="clean aero concept", topk=5, run_id="html-test")
    save_report(report, out_json=out_json, out_html=out_html, raw_dir=raw)

    assert out_json.exists()
    assert out_html.exists()
    text = out_html.read_text(encoding="utf-8")
    assert "aero 可视化报告" in text
    assert "input" in text.lower()
    assert "CAD 检索排名" in text
