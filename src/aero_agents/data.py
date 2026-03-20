from __future__ import annotations

import csv
import json
import subprocess
import shutil
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

from PIL import Image

from .utils import ensure_dir, parse_design_id_from_name


@dataclass
class DataSource:
    filename: str
    url: str
    required: bool


# Public lightweight sources only (no Globus/NESE large files).
REQUIRED_DATA_SOURCES: List[DataSource] = [
    DataSource(
        filename="DrivAerNetPlusPlus_Cd_8k_Updated.csv",
        url="https://www.dropbox.com/scl/fi/2rtchqnpmzy90uwa9wwny/DrivAerNetPlusPlus_Cd_8k_Updated.csv?rlkey=vjnjurtxfuqr40zqgupnks8sn&dl=1",
        required=True,
    ),
    DataSource(
        filename="DrivAerNetPlusPlus_CarDesign_Areas.csv",
        url="https://www.dropbox.com/scl/fi/b7fenj0wmhzqx64bj82t1/DrivAerNetPlusPlus_CarDesign_Areas.csv?rlkey=usbunuupxwmx6g49r9r7dh8zk&dl=1",
        required=True,
    ),
    DataSource(
        filename="train_design_ids.txt",
        url="https://raw.githubusercontent.com/Mohamedelrefaie/DrivAerNet/main/train_val_test_splits/train_design_ids.txt",
        required=True,
    ),
    DataSource(
        filename="val_design_ids.txt",
        url="https://raw.githubusercontent.com/Mohamedelrefaie/DrivAerNet/main/train_val_test_splits/val_design_ids.txt",
        required=True,
    ),
    DataSource(
        filename="test_design_ids.txt",
        url="https://raw.githubusercontent.com/Mohamedelrefaie/DrivAerNet/main/train_val_test_splits/test_design_ids.txt",
        required=True,
    ),
    DataSource(
        filename="sketches-CannyEdge.zip",
        url="https://dataverse.harvard.edu/api/access/datafile/12037087",
        required=True,
    ),
    DataSource(
        filename="sketches-CLIPasso.zip",
        url="https://dataverse.harvard.edu/api/access/datafile/12037088",
        required=True,
    ),
]

OPTIONAL_STYLE_DATA_SOURCES: List[DataSource] = [
    DataSource(
        filename="styled_images_Isometric.zip",
        url="https://dataverse.harvard.edu/api/access/datafile/12037108",
        required=False,
    ),
    DataSource(
        filename="styled_images_Side.zip",
        url="https://dataverse.harvard.edu/api/access/datafile/12037109",
        required=False,
    ),
]


@dataclass
class DesignMetrics:
    drag_value: float
    frontal_area: Optional[float]
    split: Optional[str]


@dataclass
class DesignTableResult:
    table: Dict[str, DesignMetrics]
    missing_area_ids: List[str]
    dropped_ids: List[str]


@dataclass
class DownloadResult:
    downloaded: List[str]
    skipped_existing: List[str]


def download_file(url: str, output_path: Path) -> None:
    ensure_dir(str(output_path.parent))
    request = urllib.request.Request(
        url,
        headers={
            # Dataverse/S3 links may reject requests without a browser-like UA.
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with output_path.open("wb") as fh:
                shutil.copyfileobj(response, fh)
    except Exception:
        # Fallback path for endpoints that apply stricter anti-bot checks.
        subprocess.run(
            ["curl", "-L", "--fail", url, "-o", str(output_path)],
            check=True,
        )


def download_public_data(raw_dir: Path, include_style: bool = True, overwrite: bool = False) -> DownloadResult:
    raw_dir = Path(raw_dir)
    ensure_dir(str(raw_dir))

    downloaded: List[str] = []
    skipped: List[str] = []

    sources = list(REQUIRED_DATA_SOURCES)
    if include_style:
        sources.extend(OPTIONAL_STYLE_DATA_SOURCES)

    for source in sources:
        out_path = raw_dir / source.filename
        if out_path.exists() and not overwrite:
            skipped.append(source.filename)
            continue
        download_file(source.url, out_path)
        downloaded.append(source.filename)

    return DownloadResult(downloaded=downloaded, skipped_existing=skipped)


def _read_single_column_ids(path: Path) -> Set[str]:
    ids: Set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            token = line.strip()
            if token:
                ids.add(token)
    return ids


def load_split_map(train_path: Path, val_path: Path, test_path: Path) -> Dict[str, str]:
    split_map: Dict[str, str] = {}

    for token in _read_single_column_ids(train_path):
        split_map[token] = "train"
    for token in _read_single_column_ids(val_path):
        split_map[token] = "val"
    for token in _read_single_column_ids(test_path):
        split_map[token] = "test"

    return split_map


def load_drag_csv(path: Path) -> Dict[str, float]:
    records: Dict[str, float] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if "ID" not in reader.fieldnames or "Drag_Value" not in reader.fieldnames:
            raise ValueError(f"Unexpected drag CSV header in {path}")
        for row in reader:
            design_id = row["ID"].strip()
            if design_id in records:
                raise ValueError(f"Duplicate drag ID found: {design_id}")
            records[design_id] = float(row["Drag_Value"])
    return records


def load_area_csv(path: Path) -> Dict[str, float]:
    records: Dict[str, float] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Unexpected area CSV header in {path}")

        # Header is `Car Design,Frontal Area (m²)` in the source file.
        id_key = reader.fieldnames[0]
        area_key = reader.fieldnames[1] if len(reader.fieldnames) > 1 else None
        if not area_key:
            raise ValueError(f"Unexpected area CSV columns in {path}")

        for row in reader:
            design_id = row[id_key].strip()
            if design_id in records:
                raise ValueError(f"Duplicate area ID found: {design_id}")
            records[design_id] = float(row[area_key])
    return records


def build_design_table(
    drag_csv: Path,
    area_csv: Path,
    train_ids: Path,
    val_ids: Path,
    test_ids: Path,
) -> DesignTableResult:
    drag = load_drag_csv(drag_csv)
    areas = load_area_csv(area_csv)
    split_map = load_split_map(train_ids, val_ids, test_ids)

    table: Dict[str, DesignMetrics] = {}
    missing_area_ids: List[str] = []

    for design_id, drag_value in drag.items():
        area = areas.get(design_id)
        if area is None:
            missing_area_ids.append(design_id)
        table[design_id] = DesignMetrics(
            drag_value=drag_value,
            frontal_area=area,
            split=split_map.get(design_id),
        )

    dropped_ids = sorted(set(areas.keys()) - set(drag.keys()))

    return DesignTableResult(
        table=table,
        missing_area_ids=sorted(missing_area_ids),
        dropped_ids=dropped_ids,
    )


def save_design_table_json(result: DesignTableResult, out_path: Path) -> None:
    payload = {
        "table": {k: asdict(v) for k, v in result.table.items()},
        "stats": {
            "num_designs": len(result.table),
            "missing_area_count": len(result.missing_area_ids),
            "missing_area_ids": result.missing_area_ids,
            "dropped_area_only_ids": result.dropped_ids,
        },
    }
    ensure_dir(str(out_path.parent))
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_design_table_json(path: Path) -> DesignTableResult:
    payload = json.loads(path.read_text(encoding="utf-8"))
    table = {
        key: DesignMetrics(
            drag_value=float(value["drag_value"]),
            frontal_area=(None if value["frontal_area"] is None else float(value["frontal_area"])),
            split=value.get("split"),
        )
        for key, value in payload["table"].items()
    }
    stats = payload.get("stats", {})
    return DesignTableResult(
        table=table,
        missing_area_ids=stats.get("missing_area_ids", []),
        dropped_ids=stats.get("dropped_area_only_ids", []),
    )


def iter_zip_images(
    zip_path: Path,
    valid_design_ids: Optional[Set[str]] = None,
) -> Iterator[Tuple[str, str, Image.Image]]:
    """Yield (image_name, design_id, image) by streaming ZIP content."""

    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.endswith("/"):
                continue
            if not name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            design_id = parse_design_id_from_name(name)
            if design_id is None:
                continue
            if valid_design_ids is not None and design_id not in valid_design_ids:
                continue

            raw = zf.read(name)
            with Image.open(BytesIO(raw)) as image:
                yield name, design_id, image.convert("RGB")


def write_manifest(manifest: dict, path: Path) -> None:
    ensure_dir(str(path.parent))
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
