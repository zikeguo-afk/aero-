from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Dict, List

from .data import build_design_table, save_design_table_json
from .features import FeatureExtractor, build_retrieval_index
from .pipeline import BUILD_METADATA_FILE, DESIGN_TABLE_FILE, SKETCH_INDEX_FILE, STYLE_INDEX_FILE
from .utils import ensure_dir


RAW_REQUIRED_FILES = {
    "drag_csv": "DrivAerNetPlusPlus_Cd_8k_Updated.csv",
    "area_csv": "DrivAerNetPlusPlus_CarDesign_Areas.csv",
    "train_ids": "train_design_ids.txt",
    "val_ids": "val_design_ids.txt",
    "test_ids": "test_design_ids.txt",
    "sketch_canny": "sketches-CannyEdge.zip",
    "sketch_clipasso": "sketches-CLIPasso.zip",
}

RAW_OPTIONAL_STYLE_FILES = [
    "styled_images_Isometric.zip",
    "styled_images_Side.zip",
]


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return path


def build_indexes(raw_dir: Path, index_dir: Path, backend: str = "clip-vit-b32", seed: int = 42) -> Dict[str, object]:
    raw_dir = Path(raw_dir)
    index_dir = Path(index_dir)
    ensure_dir(str(index_dir))

    drag_csv = _require(raw_dir / RAW_REQUIRED_FILES["drag_csv"])
    area_csv = _require(raw_dir / RAW_REQUIRED_FILES["area_csv"])
    train_ids = _require(raw_dir / RAW_REQUIRED_FILES["train_ids"])
    val_ids = _require(raw_dir / RAW_REQUIRED_FILES["val_ids"])
    test_ids = _require(raw_dir / RAW_REQUIRED_FILES["test_ids"])

    sketch_zips = [
        _require(raw_dir / RAW_REQUIRED_FILES["sketch_canny"]),
        _require(raw_dir / RAW_REQUIRED_FILES["sketch_clipasso"]),
    ]
    for path in sketch_zips:
        if not zipfile.is_zipfile(path):
            raise ValueError(f"Required sketch ZIP is invalid/corrupted: {path}")

    style_zips = []
    skipped_style_zips = []
    for name in RAW_OPTIONAL_STYLE_FILES:
        path = raw_dir / name
        if not path.exists():
            continue
        if zipfile.is_zipfile(path):
            style_zips.append(path)
        else:
            skipped_style_zips.append(str(path))

    design_table_result = build_design_table(
        drag_csv=drag_csv,
        area_csv=area_csv,
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
    )
    save_design_table_json(design_table_result, index_dir / DESIGN_TABLE_FILE)

    extractor = FeatureExtractor(backend=backend, seed=seed)

    valid_ids = set(design_table_result.table.keys())

    sketch_stats = build_retrieval_index(
        zip_paths=sketch_zips,
        valid_design_ids=valid_ids,
        extractor=extractor,
        out_path=index_dir / SKETCH_INDEX_FILE,
    )

    style_stats = None
    if style_zips:
        style_stats = build_retrieval_index(
            zip_paths=style_zips,
            valid_design_ids=valid_ids,
            extractor=extractor,
            out_path=index_dir / STYLE_INDEX_FILE,
        )

    metadata = {
        "feature_backend_requested": backend,
        "feature_backend_active": extractor.active_backend,
        "seed": seed,
        "design_table": {
            "num_designs": len(design_table_result.table),
            "missing_area_count": len(design_table_result.missing_area_ids),
            "missing_area_ids": design_table_result.missing_area_ids,
            "dropped_area_only_ids": design_table_result.dropped_ids,
        },
        "indexes": {
            "sketch": sketch_stats,
            "style": style_stats,
            "style_enabled": bool(style_zips),
            "style_skipped_invalid": skipped_style_zips,
        },
        "raw_files": {
            "sketch_zips": [str(p) for p in sketch_zips],
            "style_zips": [str(p) for p in style_zips],
        },
    }

    (index_dir / BUILD_METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
