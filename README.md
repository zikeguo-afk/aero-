# aero

This project implements a **functional replication** of the Design Agents workflow from:
- AI Agents in Engineering Design: A Multi-Agent Framework for Aesthetic and Aerodynamic Car Design

It is explicitly designed for **CPU + small storage** environments and avoids full DrivAerNet++ 3D/CFD large-file downloads.

## What This Replicates
- Multi-agent orchestration:
  - Styling Agent
  - CAD Retrieval Agent
  - Simulation Agent
  - Meshing Agent (plan-only)
- End-to-end CLI workflow (`run`, `batch`)
- Structured JSON outputs + Markdown reports

## What This Does Not Replicate
- Full 3D/CFD data reconstruction
- Paper-level numeric benchmark parity
- OpenFOAM execution on full meshes

## Install

```bash
cd /Users/hongwifi/Documents/aero
python3 -m pip install -e '.[dev]'
```

Optional CLIP backend:

```bash
python3 -m pip install -e '.[clip]'
```

## Data Download (lightweight only)

```bash
python3 -m aero_agents.cli fetch-data --raw-dir /Users/hongwifi/Documents/aero/data/raw
```

Skip style images (faster/smaller):

```bash
python3 -m aero_agents.cli fetch-data --raw-dir /Users/hongwifi/Documents/aero/data/raw --no-style
```

## Build Indexes

Default backend is `clip-vit-b32`. If unavailable, use `simple`.

```bash
python3 -m aero_agents.cli build-index \
  --raw-dir /Users/hongwifi/Documents/aero/data/raw \
  --index-dir /Users/hongwifi/Documents/aero/data/index \
  --backend clip-vit-b32
```

Fallback backend:

```bash
python3 -m aero_agents.cli build-index \
  --raw-dir /Users/hongwifi/Documents/aero/data/raw \
  --index-dir /Users/hongwifi/Documents/aero/data/index \
  --backend simple
```

## Single Run

```bash
python3 -m aero_agents.cli run \
  --index-dir /Users/hongwifi/Documents/aero/data/index \
  --raw-dir /Users/hongwifi/Documents/aero/data/raw \
  --sketch /absolute/path/to/sketch.png \
  --prompt "futuristic sports car, aggressive aerodynamic styling" \
  --topk 5 \
  --out /Users/hongwifi/Documents/aero/outputs/run_example.json
```

This writes:
- JSON report
- Markdown report (same name, `.md`)
- Visual HTML report (same name, `.html`) with input image + retrieval/simulation visualization

You can also use the installed CLI entrypoint:

```bash
aero run --help
```

## Batch Run

Create CSV with columns:
- `sketch_path`
- `prompt`
- optional: `run_id`
- optional: `topk`

Then run:

```bash
python3 -m aero_agents.cli batch \
  --index-dir /Users/hongwifi/Documents/aero/data/index \
  --input /absolute/path/to/batch.csv \
  --outdir /Users/hongwifi/Documents/aero/outputs/batch
```

## Tests

```bash
cd /Users/hongwifi/Documents/aero
pytest
```

## License Notes
- Use DrivAerNet/DrivAerNet++ data under CC BY-NC 4.0 constraints.
- This implementation does not include any large 3D/CFD payloads.
