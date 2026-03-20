from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Dict, Optional

from .agents import CADAgent, MeshingPlanAgent, SimulationAgent, StylingAgent
from .data import DesignMetrics, DesignTableResult, load_design_table_json
from .features import FeatureExtractor, RetrievalIndex
from .schemas import InputPayload, LimitsOutput, RunReport
from .utils import ensure_dir


DESIGN_TABLE_FILE = "design_table.json"
SKETCH_INDEX_FILE = "sketch_index.npz"
STYLE_INDEX_FILE = "style_index.npz"
BUILD_METADATA_FILE = "build_metadata.json"


class AeroAgentPipeline:
    def __init__(
        self,
        extractor: FeatureExtractor,
        sketch_index: RetrievalIndex,
        design_table: Dict[str, DesignMetrics],
        style_index: Optional[RetrievalIndex] = None,
    ) -> None:
        self.extractor = extractor
        self.sketch_index = sketch_index
        self.style_index = style_index
        self.design_table = design_table

        self.styling_agent = StylingAgent(
            extractor=self.extractor,
            style_index=self.style_index,
            sketch_index=self.sketch_index,
        )
        self.cad_agent = CADAgent(extractor=self.extractor, sketch_index=self.sketch_index)
        self.simulation_agent = SimulationAgent(design_table=self.design_table)
        self.meshing_agent = MeshingPlanAgent()

    @classmethod
    def from_index_dir(cls, index_dir: Path, backend_override: Optional[str] = None) -> "AeroAgentPipeline":
        index_dir = Path(index_dir)

        table_path = index_dir / DESIGN_TABLE_FILE
        sketch_path = index_dir / SKETCH_INDEX_FILE
        style_path = index_dir / STYLE_INDEX_FILE
        metadata_path = index_dir / BUILD_METADATA_FILE

        if not table_path.exists():
            raise FileNotFoundError(f"Missing design table: {table_path}")
        if not sketch_path.exists():
            raise FileNotFoundError(f"Missing sketch index: {sketch_path}")

        table_result: DesignTableResult = load_design_table_json(table_path)

        backend = "clip-vit-b32"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            backend = metadata.get("feature_backend_active") or metadata.get("feature_backend_requested") or backend

        if backend_override:
            backend = backend_override

        extractor = FeatureExtractor(backend=backend)
        sketch_index = RetrievalIndex.load(sketch_path)
        style_index = RetrievalIndex.load(style_path) if style_path.exists() else None

        return cls(
            extractor=extractor,
            sketch_index=sketch_index,
            style_index=style_index,
            design_table=table_result.table,
        )

    def run(self, sketch_path: Path, prompt: str, topk: int = 5, run_id: Optional[str] = None) -> RunReport:
        sketch_path = Path(sketch_path)
        if not sketch_path.exists():
            raise FileNotFoundError(f"Sketch image not found: {sketch_path}")

        run_id = run_id or f"run-{uuid.uuid4().hex[:8]}"

        styling = self.styling_agent.run(sketch_path=sketch_path, prompt=prompt, topk=topk)
        cad = self.cad_agent.run(sketch_path=sketch_path, topk=topk)
        simulation = self.simulation_agent.run([x.design_id for x in cad.topk])
        meshing = self.meshing_agent.run([x.design_id for x in cad.topk])

        warnings = []
        if styling.status != "ok":
            warnings.append(styling.message or "Styling agent fallback is active.")

        reasons = [
            "No full DrivAerNet++ 3D/CFD (Globus/NESE) data is loaded in this setup.",
            "Meshing and CFD are plan-only in this replication; no OpenFOAM execution is performed.",
            "Paper-level numeric reproducibility is out of scope for CPU + small-storage mode.",
        ]
        if self.extractor.active_backend != "clip-vit-b32":
            reasons.append(
                "CLIP ViT-B/32 backend is unavailable in this environment; deterministic simple feature backend is used."
            )

        limits = LimitsOutput(
            paper_level_reproducibility=False,
            reasons=reasons,
        )

        return RunReport(
            run_id=run_id,
            input=InputPayload(sketch_path=str(sketch_path), prompt=prompt),
            styling=styling,
            cad_retrieval=cad,
            simulation=simulation,
            meshing_plan=meshing,
            limits=limits,
            warnings=warnings,
        )


def render_markdown_report(report: RunReport) -> str:
    lines = [
        f"# aero Run Report - {report.run_id}",
        "",
        "## Input",
        f"- Sketch: `{report.input.sketch_path}`",
        f"- Prompt: {report.input.prompt}",
        "",
        "## Styling Agent",
        f"- Status: `{report.styling.status}`",
    ]

    if report.styling.references:
        lines.append("- Top style references:")
        for ref in report.styling.references:
            lines.append(f"  - `{ref.design_id}` ({ref.image_name}) score={ref.score:.4f}")
    else:
        lines.append("- No references returned.")

    lines.extend(["", "## CAD Retrieval Agent"])
    if report.cad_retrieval.topk:
        for item in report.cad_retrieval.topk:
            lines.append(f"- `{item.design_id}` score={item.score:.4f}")
    else:
        lines.append("- No design retrieved.")

    lines.extend(["", "## Simulation Agent"])
    if report.simulation.records:
        for rec in report.simulation.records:
            area = "NA" if rec.frontal_area is None else f"{rec.frontal_area:.3f}"
            lines.append(
                f"- `{rec.design_id}`: Cd={rec.drag_value:.6f}, Area={area}, Percentile={rec.drag_percentile:.2f}%"
            )
    else:
        lines.append("- No simulation records available.")

    lines.extend(["", "## Meshing Agent (Plan-Only)"])
    lines.append(f"- Status: `{report.meshing_plan.status}`")
    for step in report.meshing_plan.recommended_steps:
        lines.append(f"- {step}")

    lines.extend(["", "## Limits"])
    lines.append(f"- Paper-level reproducibility: `{report.limits.paper_level_reproducibility}`")
    for reason in report.limits.reasons:
        lines.append(f"- {reason}")

    if report.warnings:
        lines.extend(["", "## Warnings"])
        for warning in report.warnings:
            lines.append(f"- {warning}")

    return "\n".join(lines) + "\n"


def save_report(
    report: RunReport,
    out_json: Path,
    out_md: Optional[Path] = None,
    out_html: Optional[Path] = None,
    raw_dir: Optional[Path] = None,
) -> None:
    out_json = Path(out_json)
    ensure_dir(str(out_json.parent))
    out_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    md_path = Path(out_md) if out_md else out_json.with_suffix(".md")
    ensure_dir(str(md_path.parent))
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    html_path = Path(out_html) if out_html else out_json.with_suffix(".html")
    ensure_dir(str(html_path.parent))
    from .web_report import render_html_report

    render_html_report(report, out_html=html_path, raw_dir=(Path(raw_dir) if raw_dir else None))
