from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class InputPayload:
    sketch_path: str
    prompt: str


@dataclass
class ReferenceItem:
    image_name: str
    design_id: str
    score: float


@dataclass
class StylingOutput:
    status: str
    references: List[ReferenceItem] = field(default_factory=list)
    message: str = ""


@dataclass
class RetrievalItem:
    design_id: str
    score: float


@dataclass
class CADRetrievalOutput:
    topk: List[RetrievalItem] = field(default_factory=list)


@dataclass
class SimulationRecord:
    design_id: str
    drag_value: float
    frontal_area: Optional[float]
    drag_percentile: float


@dataclass
class NeighborRecord:
    design_id: str
    drag_value: float
    delta_cd: float


@dataclass
class SimulationOutput:
    records: List[SimulationRecord] = field(default_factory=list)
    neighbors: List[NeighborRecord] = field(default_factory=list)


@dataclass
class MeshingPlanOutput:
    status: str
    recommended_steps: List[str] = field(default_factory=list)
    openfoam_templates: List[str] = field(default_factory=list)
    blocked_by: List[str] = field(default_factory=list)


@dataclass
class LimitsOutput:
    paper_level_reproducibility: bool
    reasons: List[str] = field(default_factory=list)


@dataclass
class RunReport:
    run_id: str
    input: InputPayload
    styling: StylingOutput
    cad_retrieval: CADRetrievalOutput
    simulation: SimulationOutput
    meshing_plan: MeshingPlanOutput
    limits: LimitsOutput
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
