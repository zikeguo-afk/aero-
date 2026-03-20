from __future__ import annotations

import csv
import zipfile
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pytest
from PIL import Image


DESIGN_IDS: List[str] = [
    "E_S_WWC_WM_001",
    "E_S_WWC_WM_002",
    "E_S_WWC_WM_003",
    "F_S_WWC_WM_001",
    "F_S_WWC_WM_002",
    "N_S_WWS_WM_001",
    "N_S_WWS_WM_002",
    "F_D_WM_WW_0001",
]


def _image_for_id(design_id: str, size: int = 64) -> Image.Image:
    rng = np.random.default_rng(abs(hash(design_id)) % (2**32))
    arr = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def _write_zip(zip_path: Path, names: Iterable[str]) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in names:
            design_id = "_".join(Path(name).stem.split("_")[:5])
            img = _image_for_id(design_id)
            from io import BytesIO

            buf = BytesIO()
            img.save(buf, format="PNG")
            zf.writestr(name, buf.getvalue())


@pytest.fixture
def synthetic_raw_data(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    # drag csv
    with (raw / "DrivAerNetPlusPlus_Cd_8k_Updated.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ID", "Drag_Value"])
        for idx, design_id in enumerate(DESIGN_IDS):
            writer.writerow([design_id, 0.2 + idx * 0.01])

    # area csv
    with (raw / "DrivAerNetPlusPlus_CarDesign_Areas.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Car Design", "Frontal Area (m²)"])
        for idx, design_id in enumerate(DESIGN_IDS):
            writer.writerow([design_id, 2.0 + idx * 0.05])

    # split ids
    (raw / "train_design_ids.txt").write_text("\n".join(DESIGN_IDS[:4]) + "\n", encoding="utf-8")
    (raw / "val_design_ids.txt").write_text("\n".join(DESIGN_IDS[4:6]) + "\n", encoding="utf-8")
    (raw / "test_design_ids.txt").write_text("\n".join(DESIGN_IDS[6:]) + "\n", encoding="utf-8")

    # sketch zips
    canny_names = [f"matched_sketches-CannyEdge/{design_id}.png" for design_id in DESIGN_IDS]
    clipasso_names = [
        f"matched_sketches-CLIPasso_25strokes_seed0/{design_id}_25strokes_seed0.png" for design_id in DESIGN_IDS
    ]
    _write_zip(raw / "sketches-CannyEdge.zip", canny_names)
    _write_zip(raw / "sketches-CLIPasso.zip", clipasso_names)

    # style zips
    style_iso_names = [f"styled_isometric/{design_id}_iso.png" for design_id in DESIGN_IDS]
    style_side_names = [f"styled_side/{design_id}_side.png" for design_id in DESIGN_IDS]
    _write_zip(raw / "styled_images_Isometric.zip", style_iso_names)
    _write_zip(raw / "styled_images_Side.zip", style_side_names)

    # Query sketches for integration tests.
    query_dir = tmp_path / "queries"
    query_dir.mkdir(parents=True, exist_ok=True)
    for design_id in DESIGN_IDS[:3]:
        _image_for_id(design_id).save(query_dir / f"{design_id}.png")

    return tmp_path
