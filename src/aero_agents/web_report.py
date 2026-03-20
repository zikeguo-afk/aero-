from __future__ import annotations

import html
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from .schemas import RunReport


def _fmt_score(value: float) -> str:
    return f"{value:.4f}"


def _copy_input_image(sketch_path: Path, assets_dir: Path) -> Optional[str]:
    if not sketch_path.exists():
        return None
    suffix = sketch_path.suffix.lower() or ".png"
    target = assets_dir / f"input{suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sketch_path, target)
    return target.name


def _extract_reference_image(member: str, raw_dir: Path, out_path: Path) -> bool:
    candidates = [
        raw_dir / "styled_images_Isometric.zip",
        raw_dir / "styled_images_Side.zip",
        raw_dir / "sketches-CannyEdge.zip",
        raw_dir / "sketches-CLIPasso.zip",
    ]
    for zip_path in candidates:
        if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
            continue
        with zipfile.ZipFile(zip_path, "r") as zf:
            if member in zf.namelist():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                return True
    return False


def _render_reference_cards(report: RunReport, raw_dir: Optional[Path], assets_rel: str, assets_dir: Path) -> str:
    cards: List[str] = []
    for idx, ref in enumerate(report.styling.references, start=1):
        img_html = '<div class="ref-ph">No Preview</div>'
        if raw_dir is not None:
            filename = f"ref_{idx:02d}.png"
            out_img = assets_dir / filename
            if _extract_reference_image(ref.image_name, raw_dir, out_img):
                img_html = f'<img src="{assets_rel}/{filename}" alt="{html.escape(ref.design_id)}" loading="lazy" />'

        cards.append(
            "\n".join(
                [
                    '<article class="ref-card reveal">',
                    f"{img_html}",
                    '<div class="ref-meta">',
                    f"<h4>{html.escape(ref.design_id)}</h4>",
                    f"<p>{html.escape(ref.image_name)}</p>",
                    f"<span>score {_fmt_score(ref.score)}</span>",
                    "</div>",
                    "</article>",
                ]
            )
        )

    if not cards:
        return '<p class="muted">No styling references available.</p>'
    return "\n".join(cards)


def _render_cad_bars(report: RunReport) -> str:
    items = report.cad_retrieval.topk
    if not items:
        return '<p class="muted">No CAD retrieval results.</p>'

    scores = [item.score for item in items]
    min_score = min(scores)
    max_score = max(scores)
    bars: List[str] = []

    for rank, item in enumerate(items, start=1):
        if max_score - min_score > 1e-9:
            width = 28 + 72 * ((item.score - min_score) / (max_score - min_score))
        else:
            width = max(40, 100 - (rank - 1) * 8)
        bars.append(
            "\n".join(
                [
                    '<div class="bar-row reveal">',
                    f'<div class="bar-label"><strong>#{rank}</strong> {html.escape(item.design_id)}</div>',
                    '<div class="bar-track">',
                    f'<div class="bar-fill" style="width:{width:.2f}%"></div>',
                    "</div>",
                    f'<div class="bar-score">{_fmt_score(item.score)}</div>',
                    "</div>",
                ]
            )
        )

    return "\n".join(bars)


def _render_sim_rows(report: RunReport) -> str:
    if not report.simulation.records:
        return '<tr><td colspan="5" class="muted">No simulation records.</td></tr>'

    rows: List[str] = []
    for rec in report.simulation.records:
        area = "NA" if rec.frontal_area is None else f"{rec.frontal_area:.3f}"
        pct = max(0.0, min(100.0, rec.drag_percentile))
        rows.append(
            "\n".join(
                [
                    "<tr>",
                    f"<td>{html.escape(rec.design_id)}</td>",
                    f"<td>{rec.drag_value:.6f}</td>",
                    f"<td>{area}</td>",
                    (
                        '<td>'
                        f'<div class="pct-wrap"><span class="pct-value">{pct:.2f}%</span>'
                        f'<div class="pct-track"><div class="pct-fill" style="width:{pct:.2f}%"></div></div>'
                        "</div></td>"
                    ),
                    "</tr>",
                ]
            )
        )
    return "\n".join(rows)


def _render_neighbors(report: RunReport) -> str:
    if not report.simulation.neighbors:
        return '<p class="muted">No neighbor comparisons.</p>'

    items = []
    for n in report.simulation.neighbors:
        items.append(
            f"<li><strong>{html.escape(n.design_id)}</strong> · Cd {n.drag_value:.6f} · ΔCd {n.delta_cd:.6f}</li>"
        )
    return "<ul class=\"neighbors\">" + "\n".join(items) + "</ul>"


def render_html_report(report: RunReport, out_html: Path, raw_dir: Optional[Path] = None) -> Path:
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)

    assets_dir = out_html.parent / f"{out_html.stem}_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    assets_rel = assets_dir.name

    input_rel = _copy_input_image(Path(report.input.sketch_path), assets_dir)
    refs_html = _render_reference_cards(report, raw_dir, assets_rel, assets_dir)
    cad_bars_html = _render_cad_bars(report)
    sim_rows_html = _render_sim_rows(report)
    neighbor_html = _render_neighbors(report)

    warnings_html = "".join(f"<li>{html.escape(w)}</li>" for w in report.warnings) or "<li>None</li>"
    limits_html = "".join(f"<li>{html.escape(r)}</li>" for r in report.limits.reasons)
    steps_html = "".join(f"<li>{html.escape(s)}</li>" for s in report.meshing_plan.recommended_steps)

    input_image_html = (
        f'<img src="{assets_rel}/{input_rel}" alt="input sketch" class="input-img" />'
        if input_rel
        else '<div class="input-missing">Input image not found on disk.</div>'
    )

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>aero · {html.escape(report.run_id)}</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Sans:wght@400;500;700&display=swap');
    :root {{
      --bg: #f8f5ef;
      --bg2: #eef4f1;
      --ink: #1a2b2a;
      --muted: #4e6664;
      --card: #ffffffcc;
      --line: #c9d9d4;
      --accent: #0f766e;
      --accent2: #d97706;
      --shadow: 0 18px 40px rgba(15, 36, 34, 0.08);
      --radius: 18px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--ink);
      font-family: 'IBM Plex Sans', 'Avenir Next', sans-serif;
      background:
        radial-gradient(circle at 8% 12%, #fef2cf 0 16%, transparent 36%),
        radial-gradient(circle at 88% 0%, #cae9de 0 18%, transparent 38%),
        linear-gradient(160deg, var(--bg), var(--bg2));
      min-height: 100vh;
    }}
    .wrap {{ max-width: 1220px; margin: 0 auto; padding: 26px 18px 56px; }}
    .hero {{
      background: linear-gradient(130deg, #f9faf6, #f4f9f7 52%, #fff4e6);
      border: 1px solid var(--line);
      border-radius: calc(var(--radius) + 6px);
      box-shadow: var(--shadow);
      padding: 22px 24px;
      margin-bottom: 18px;
      animation: rise .6s ease;
    }}
    .hero h1 {{ margin: 0 0 8px; font-family: 'Space Grotesk', sans-serif; font-weight: 700; letter-spacing: .2px; }}
    .hero p {{ margin: 0; color: var(--muted); }}
    .grid {{ display: grid; grid-template-columns: 1.2fr .8fr; gap: 16px; }}
    .section {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 16px;
      backdrop-filter: blur(3px);
    }}
    h2 {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.12rem; margin: 0 0 10px; }}
    .muted {{ color: var(--muted); }}
    .input-img {{ width: 100%; max-height: 340px; object-fit: contain; background: #f6f7f8; border-radius: 12px; border: 1px solid var(--line); }}
    .prompt {{ margin-top: 8px; padding: 10px 12px; border-radius: 12px; border-left: 4px solid var(--accent2); background: #fff8ef; color: #5c4a2f; }}
    .ref-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 12px; }}
    .ref-card {{ border: 1px solid var(--line); border-radius: 13px; overflow: hidden; background: white; }}
    .ref-card img {{ width: 100%; height: 112px; object-fit: cover; display: block; }}
    .ref-ph {{ height: 112px; display: grid; place-items: center; color: #6f7f7b; background: repeating-linear-gradient(45deg,#f4f7f6,#f4f7f6 10px,#edf2f0 10px,#edf2f0 20px); }}
    .ref-meta {{ padding: 10px; }}
    .ref-meta h4 {{ margin: 0 0 6px; font-size: .95rem; }}
    .ref-meta p {{ margin: 0 0 6px; color: #647a76; font-size: .78rem; line-height: 1.2; word-break: break-all; }}
    .ref-meta span {{ color: #0d5f58; font-weight: 600; font-size: .84rem; }}
    .bar-row {{ display: grid; grid-template-columns: minmax(180px, 1fr) 2fr 72px; gap: 10px; align-items: center; margin-bottom: 10px; }}
    .bar-label {{ font-size: .92rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
    .bar-track {{ height: 11px; border-radius: 999px; background: #e7f0ee; overflow: hidden; border: 1px solid #d4e4df; }}
    .bar-fill {{ height: 100%; background: linear-gradient(90deg, var(--accent), #19a290); }}
    .bar-score {{ text-align: right; color: #30504c; font-weight: 600; font-size: .87rem; }}
    table {{ width: 100%; border-collapse: collapse; font-size: .9rem; }}
    th, td {{ border-bottom: 1px solid #dde7e3; padding: 8px 6px; text-align: left; }}
    th {{ color: #355b56; background: #f8fcfa; }}
    .pct-wrap {{ display: grid; grid-template-columns: 68px 1fr; align-items: center; gap: 8px; }}
    .pct-value {{ font-size: .8rem; color: #4d6964; }}
    .pct-track {{ height: 8px; border-radius: 999px; background: #ecf4f2; overflow: hidden; }}
    .pct-fill {{ height: 100%; background: linear-gradient(90deg, #d97706, #f0b545); }}
    .neighbors {{ margin: 8px 0 0; padding-left: 18px; }}
    .neighbors li {{ margin-bottom: 6px; }}
    .stack {{ display: grid; gap: 16px; }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: .8rem; font-weight: 700; background: #e8f5f3; color: #0f5f57; border: 1px solid #bfe4dd; }}
    ul.tight {{ margin-top: 8px; padding-left: 18px; }}
    ul.tight li {{ margin-bottom: 6px; }}
    .reveal {{ animation: rise .5s ease both; }}
    @keyframes rise {{ from {{ opacity: 0; transform: translateY(6px); }} to {{ opacity: 1; transform: translateY(0); }} }}
    @media (max-width: 1020px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <main class="wrap">
    <section class="hero">
      <h1>aero 可视化报告</h1>
      <p>Run ID: <strong>{html.escape(report.run_id)}</strong> · Styling: <span class="badge">{html.escape(report.styling.status)}</span> · Top-K: {len(report.cad_retrieval.topk)}</p>
    </section>

    <section class="grid">
      <div class="stack">
        <article class="section reveal">
          <h2>输入草图</h2>
          {input_image_html}
          <div class="prompt">{html.escape(report.input.prompt)}</div>
        </article>

        <article class="section reveal">
          <h2>Styling 参考</h2>
          <p class="muted">展示用于参考的图像/草图检索结果（含 fallback）。</p>
          <div class="ref-grid">
            {refs_html}
          </div>
        </article>

        <article class="section reveal">
          <h2>Simulation 结果</h2>
          <table>
            <thead>
              <tr><th>Design ID</th><th>Cd</th><th>Area</th><th>Percentile</th></tr>
            </thead>
            <tbody>
              {sim_rows_html}
            </tbody>
          </table>
          <h2 style="margin-top:14px;">近邻对比</h2>
          {neighbor_html}
        </article>
      </div>

      <div class="stack">
        <article class="section reveal">
          <h2>CAD 检索排名</h2>
          {cad_bars_html}
        </article>

        <article class="section reveal">
          <h2>Meshing Plan（仅计划）</h2>
          <ul class="tight">{steps_html}</ul>
        </article>

        <article class="section reveal">
          <h2>限制与告警</h2>
          <p><strong>paper_level_reproducibility</strong>: {str(report.limits.paper_level_reproducibility).lower()}</p>
          <ul class="tight">{limits_html}</ul>
          <h3 style="font-family:'Space Grotesk',sans-serif;margin:10px 0 6px;">Warnings</h3>
          <ul class="tight">{warnings_html}</ul>
        </article>
      </div>
    </section>
  </main>
</body>
</html>
"""

    out_html.write_text(html_doc, encoding="utf-8")
    return out_html
