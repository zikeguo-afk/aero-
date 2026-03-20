from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

from .builder import build_indexes
from .data import download_public_data
from .pipeline import AeroAgentPipeline, save_report
from .utils import ensure_dir


def _default_raw_dir() -> Path:
    return Path.cwd() / "data" / "raw"


def _default_index_dir() -> Path:
    return Path.cwd() / "data" / "index"


def _default_output_dir() -> Path:
    return Path.cwd() / "outputs"


def cmd_fetch_data(args: argparse.Namespace) -> None:
    result = download_public_data(
        raw_dir=Path(args.raw_dir),
        include_style=not args.no_style,
        overwrite=args.overwrite,
    )

    payload = {
        "downloaded": result.downloaded,
        "skipped_existing": result.skipped_existing,
    }
    print(json.dumps(payload, indent=2))


def cmd_build_index(args: argparse.Namespace) -> None:
    metadata = build_indexes(
        raw_dir=Path(args.raw_dir),
        index_dir=Path(args.index_dir),
        backend=args.backend,
        seed=args.seed,
    )
    print(json.dumps(metadata, indent=2))


def cmd_run(args: argparse.Namespace) -> None:
    pipeline = AeroAgentPipeline.from_index_dir(
        index_dir=Path(args.index_dir),
        backend_override=args.backend,
    )

    report = pipeline.run(
        sketch_path=Path(args.sketch),
        prompt=args.prompt,
        topk=args.topk,
        run_id=args.run_id,
    )

    out_json = Path(args.out)
    out_md = Path(args.out_md) if args.out_md else None
    out_html = Path(args.out_html) if args.out_html else None
    save_report(
        report,
        out_json=out_json,
        out_md=out_md,
        out_html=out_html,
        raw_dir=Path(args.raw_dir),
    )

    payload = {
        "out_json": str(out_json),
        "out_md": str(out_md) if out_md else str(out_json.with_suffix(".md")),
        "out_html": str(out_html) if out_html else str(out_json.with_suffix(".html")),
        "run_id": report.run_id,
    }
    print(json.dumps(payload, indent=2))


def _resolve_sketch_path(raw: str, input_csv: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    # Prefer path relative to batch csv, then cwd.
    candidate = input_csv.parent / p
    if candidate.exists():
        return candidate
    return Path.cwd() / p


def cmd_batch(args: argparse.Namespace) -> None:
    input_csv = Path(args.input)
    outdir = Path(args.outdir)
    ensure_dir(str(outdir))

    pipeline = AeroAgentPipeline.from_index_dir(
        index_dir=Path(args.index_dir),
        backend_override=args.backend,
    )

    results: List[dict] = []

    with input_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"sketch_path", "prompt"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Batch CSV missing required columns: {sorted(missing)}")

        for idx, row in enumerate(reader, start=1):
            run_id = row.get("run_id") or f"batch-{idx:03d}"
            topk = int(row.get("topk") or args.topk)
            sketch_path = _resolve_sketch_path(row["sketch_path"], input_csv)

            report = pipeline.run(
                sketch_path=sketch_path,
                prompt=row["prompt"],
                topk=topk,
                run_id=run_id,
            )

            out_json = outdir / f"{run_id}.json"
            save_report(
                report,
                out_json=out_json,
                raw_dir=Path(args.raw_dir),
            )

            results.append(
                {
                    "run_id": run_id,
                    "out_json": str(out_json),
                    "out_html": str(out_json.with_suffix(".html")),
                    "styling_status": report.styling.status,
                    "top_design": report.cad_retrieval.topk[0].design_id if report.cad_retrieval.topk else None,
                    "warnings": report.warnings,
                }
            )

    summary_path = outdir / "batch_summary.md"
    lines = [
        "# Batch Summary",
        "",
        f"- Total runs: {len(results)}",
        f"- Output directory: `{outdir}`",
        "",
        "## Runs",
    ]
    for item in results:
        lines.append(
            f"- `{item['run_id']}` -> `{item['out_json']}` | html=`{item['out_html']}` | style=`{item['styling_status']}` | top=`{item['top_design']}`"
        )
        for warning in item["warnings"]:
            lines.append(f"  - warning: {warning}")

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), "runs": len(results)}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aero")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch-data", help="Download required lightweight public data")
    p_fetch.add_argument("--raw-dir", default=str(_default_raw_dir()))
    p_fetch.add_argument("--no-style", action="store_true", help="Skip optional style ZIP downloads")
    p_fetch.add_argument("--overwrite", action="store_true")
    p_fetch.set_defaults(func=cmd_fetch_data)

    p_build = sub.add_parser("build-index", help="Build sketch/style retrieval indexes")
    p_build.add_argument("--raw-dir", default=str(_default_raw_dir()))
    p_build.add_argument("--index-dir", default=str(_default_index_dir()))
    p_build.add_argument("--backend", default="clip-vit-b32", choices=["clip-vit-b32", "simple", "auto"])
    p_build.add_argument("--seed", type=int, default=42)
    p_build.set_defaults(func=cmd_build_index)

    p_run = sub.add_parser("run", help="Run one end-to-end agent workflow")
    p_run.add_argument("--index-dir", default=str(_default_index_dir()))
    p_run.add_argument("--backend", default=None, choices=["clip-vit-b32", "simple", "auto"])
    p_run.add_argument("--sketch", required=True)
    p_run.add_argument("--prompt", required=True)
    p_run.add_argument("--topk", type=int, default=5)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--out-md", default=None)
    p_run.add_argument("--out-html", default=None)
    p_run.add_argument("--raw-dir", default=str(_default_raw_dir()))
    p_run.set_defaults(func=cmd_run)

    p_batch = sub.add_parser("batch", help="Run workflow for a CSV batch")
    p_batch.add_argument("--index-dir", default=str(_default_index_dir()))
    p_batch.add_argument("--backend", default=None, choices=["clip-vit-b32", "simple", "auto"])
    p_batch.add_argument("--input", required=True, help="CSV with columns: sketch_path,prompt[,run_id,topk]")
    p_batch.add_argument("--outdir", required=True)
    p_batch.add_argument("--topk", type=int, default=5)
    p_batch.add_argument("--raw-dir", default=str(_default_raw_dir()))
    p_batch.set_defaults(func=cmd_batch)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
