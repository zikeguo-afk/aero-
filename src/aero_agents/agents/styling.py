from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PIL import Image

from ..features import FeatureExtractor, RetrievalIndex
from ..schemas import ReferenceItem, StylingOutput
from ..utils import normalize_vector


class StylingAgent:
    def __init__(
        self,
        extractor: FeatureExtractor,
        style_index: Optional[RetrievalIndex],
        sketch_index: RetrievalIndex,
    ) -> None:
        self.extractor = extractor
        self.style_index = style_index
        self.sketch_index = sketch_index

    def run(self, sketch_path: Path, prompt: str, topk: int = 5) -> StylingOutput:
        with Image.open(sketch_path) as img:
            sketch_vec = self.extractor.embed_image(img.convert("RGB"))

        text_vec = self.extractor.embed_text(prompt)
        # Keep the query tied to the prompt while preserving shape cues.
        query_vec = normalize_vector((0.65 * text_vec) + (0.35 * sketch_vec))

        status = "ok"
        message = ""
        index = self.style_index
        if index is None:
            status = "fallback_to_sketch_references"
            message = "Style index missing. Falling back to sketch references."
            index = self.sketch_index

        results = index.query(query_vec, topk=topk)
        refs: List[ReferenceItem] = [
            ReferenceItem(
                image_name=item.image_name,
                design_id=item.design_id,
                score=item.score,
            )
            for item in results
        ]

        return StylingOutput(status=status, references=refs, message=message)
