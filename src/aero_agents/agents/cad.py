from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from PIL import Image

from ..features import FeatureExtractor, RetrievalIndex
from ..schemas import CADRetrievalOutput, RetrievalItem


class CADAgent:
    def __init__(self, extractor: FeatureExtractor, sketch_index: RetrievalIndex) -> None:
        self.extractor = extractor
        self.sketch_index = sketch_index

    def run(self, sketch_path: Path, topk: int = 5) -> CADRetrievalOutput:
        with Image.open(sketch_path) as img:
            query = self.extractor.embed_image(img.convert("RGB"))

        # Pull a wider candidate pool and then deduplicate by design id.
        raw = self.sketch_index.query(query, topk=max(5 * topk, topk))
        seen: Dict[str, float] = {}
        ordered: List[RetrievalItem] = []

        for item in raw:
            if item.design_id in seen:
                continue
            seen[item.design_id] = item.score
            ordered.append(RetrievalItem(design_id=item.design_id, score=item.score))
            if len(ordered) >= topk:
                break

        return CADRetrievalOutput(topk=ordered)
