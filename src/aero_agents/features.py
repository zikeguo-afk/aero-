from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
from PIL import Image

from .data import iter_zip_images
from .utils import normalize_vector, stable_hash_int


class FeatureExtractor:
    """Unified feature extractor.

    Default backend is CLIP ViT-B/32. If dependencies are unavailable and
    backend="auto", falls back to a deterministic lightweight encoder.
    """

    def __init__(self, backend: str = "clip-vit-b32", device: str = "cpu", seed: int = 42) -> None:
        self.requested_backend = backend
        self.device = device
        self.seed = seed
        self.active_backend = backend
        self._dim = 512

        self._clip_model = None
        self._clip_processor = None
        self._torch = None

        if backend == "clip-vit-b32":
            self._init_clip()
        elif backend == "simple":
            self._init_simple()
        elif backend == "auto":
            try:
                self._init_clip()
            except Exception:
                self.active_backend = "simple"
                self._init_simple()
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    @property
    def dimension(self) -> int:
        return self._dim

    def _init_clip(self) -> None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except Exception as exc:
            raise RuntimeError(
                "CLIP backend requested but torch/transformers is unavailable. "
                "Install optional dependency: pip install 'aero[clip]'"
            ) from exc

        self._torch = torch
        self._clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self._clip_model.eval()
        self._clip_model.to(self.device)

        # CLIP ViT-B/32 image/text embedding dimension.
        self._dim = int(self._clip_model.config.projection_dim)

    def _init_simple(self) -> None:
        # Deterministic, dependency-free image featurization.
        # No heavy model downloads; used for CPU-only test/fallback paths.
        self._dim = 512

    def embed_image(self, image: Image.Image) -> np.ndarray:
        if self.active_backend == "clip-vit-b32":
            return self._embed_image_clip(image)
        return self._embed_image_simple(image)

    def embed_text(self, text: str) -> np.ndarray:
        if self.active_backend == "clip-vit-b32":
            return self._embed_text_clip(text)
        return self._embed_text_simple(text)

    def _embed_image_clip(self, image: Image.Image) -> np.ndarray:
        assert self._clip_processor is not None and self._clip_model is not None and self._torch is not None

        with self._torch.no_grad():
            inputs = self._clip_processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            feats = self._clip_model.get_image_features(**inputs)
            vec = feats[0].detach().cpu().numpy().astype(np.float32)
        return normalize_vector(vec)

    def _embed_text_clip(self, text: str) -> np.ndarray:
        assert self._clip_processor is not None and self._clip_model is not None and self._torch is not None

        with self._torch.no_grad():
            inputs = self._clip_processor(text=[text], return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            feats = self._clip_model.get_text_features(**inputs)
            vec = feats[0].detach().cpu().numpy().astype(np.float32)
        return normalize_vector(vec)

    def _embed_image_simple(self, image: Image.Image) -> np.ndarray:
        arr = np.asarray(image.resize((24, 24), Image.BILINEAR), dtype=np.float32) / 255.0
        flat = arr.reshape(-1)

        if flat.size >= self._dim:
            vec = flat[: self._dim].copy()
        else:
            vec = np.zeros((self._dim,), dtype=np.float32)
            vec[: flat.size] = flat

        # Inject lightweight global color statistics.
        means = arr.mean(axis=(0, 1))
        stds = arr.std(axis=(0, 1))
        vec[:3] = means
        vec[3:6] = stds
        return normalize_vector(vec)

    def _embed_text_simple(self, text: str) -> np.ndarray:
        vec = np.zeros((self._dim,), dtype=np.float32)
        tokens = [tok for tok in text.lower().split() if tok]
        if not tokens:
            return vec

        for tok in tokens:
            h = stable_hash_int(tok, bits=64)
            idx = h % self._dim
            sign = -1.0 if (h >> 1) & 1 else 1.0
            vec[idx] += sign

        return normalize_vector(vec)


@dataclass
class RetrievalResult:
    index: int
    design_id: str
    image_name: str
    score: float


@dataclass
class RetrievalIndex:
    embeddings: np.ndarray
    design_ids: np.ndarray
    image_names: np.ndarray

    @classmethod
    def load(cls, path: Path) -> "RetrievalIndex":
        arr = np.load(path, allow_pickle=False)
        return cls(
            embeddings=arr["embeddings"].astype(np.float32),
            design_ids=arr["design_ids"],
            image_names=arr["image_names"],
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            embeddings=self.embeddings.astype(np.float32),
            design_ids=self.design_ids,
            image_names=self.image_names,
        )

    def query(self, vector: np.ndarray, topk: int = 5) -> List[RetrievalResult]:
        if len(self.embeddings) == 0:
            return []

        query = normalize_vector(vector)
        # Use explicit einsum for stable behavior across local BLAS backends.
        scores = np.einsum(
            "ij,j->i",
            self.embeddings.astype(np.float64, copy=False),
            query.astype(np.float64, copy=False),
            optimize=True,
        ).astype(np.float32)
        topk = min(topk, len(scores))

        # Full sort keeps deterministic ordering across platforms.
        order = np.argsort(-scores)[:topk]
        return [
            RetrievalResult(
                index=int(idx),
                design_id=str(self.design_ids[idx]),
                image_name=str(self.image_names[idx]),
                score=float(scores[idx]),
            )
            for idx in order
        ]


def build_retrieval_index(
    zip_paths: Sequence[Path],
    valid_design_ids: Set[str],
    extractor: FeatureExtractor,
    out_path: Path,
    metadata_path: Optional[Path] = None,
) -> Dict[str, int]:
    embeddings: List[np.ndarray] = []
    design_ids: List[str] = []
    image_names: List[str] = []

    per_zip_counts: Dict[str, int] = {}
    skipped_missing_zip = 0

    for zip_path in zip_paths:
        zip_path = Path(zip_path)
        if not zip_path.exists():
            skipped_missing_zip += 1
            continue

        count = 0
        for image_name, design_id, image in iter_zip_images(zip_path, valid_design_ids=valid_design_ids):
            embeddings.append(extractor.embed_image(image))
            design_ids.append(design_id)
            image_names.append(image_name)
            count += 1

        per_zip_counts[zip_path.name] = count

    if embeddings:
        matrix = np.stack(embeddings, axis=0).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True).clip(min=1e-12)
    else:
        matrix = np.zeros((0, extractor.dimension), dtype=np.float32)

    index = RetrievalIndex(
        embeddings=matrix,
        design_ids=np.array(design_ids),
        image_names=np.array(image_names),
    )
    index.save(out_path)

    stats = {
        "num_vectors": int(len(design_ids)),
        "dimension": int(extractor.dimension),
        "skipped_missing_zip": int(skipped_missing_zip),
        "num_unique_design_ids": int(len(set(design_ids))),
    }

    if metadata_path is not None:
        payload = {
            "backend_requested": extractor.requested_backend,
            "backend_active": extractor.active_backend,
            "stats": stats,
            "per_zip_counts": per_zip_counts,
            "zip_paths": [str(Path(p)) for p in zip_paths],
        }
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return stats
