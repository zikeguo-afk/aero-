from __future__ import annotations

from typing import Dict, List

from ..data import DesignMetrics
from ..schemas import NeighborRecord, SimulationOutput, SimulationRecord


class SimulationAgent:
    def __init__(self, design_table: Dict[str, DesignMetrics]) -> None:
        self.design_table = design_table
        self.sorted_drag = sorted((v.drag_value, k) for k, v in design_table.items())

    def _drag_percentile(self, drag_value: float) -> float:
        if not self.sorted_drag:
            return 0.0

        # Percentile among available drag values (lower is better).
        num_leq = 0
        for dv, _ in self.sorted_drag:
            if dv <= drag_value:
                num_leq += 1
            else:
                break
        return 100.0 * num_leq / len(self.sorted_drag)

    def run(self, design_ids: List[str], neighbor_k: int = 5) -> SimulationOutput:
        records: List[SimulationRecord] = []

        for design_id in design_ids:
            metrics = self.design_table.get(design_id)
            if metrics is None:
                continue

            records.append(
                SimulationRecord(
                    design_id=design_id,
                    drag_value=float(metrics.drag_value),
                    frontal_area=(None if metrics.frontal_area is None else float(metrics.frontal_area)),
                    drag_percentile=float(self._drag_percentile(metrics.drag_value)),
                )
            )

        neighbors: List[NeighborRecord] = []
        if records:
            anchor = records[0]
            diffs: List[tuple] = []
            for cand_id, metrics in self.design_table.items():
                if cand_id == anchor.design_id:
                    continue
                delta = abs(metrics.drag_value - anchor.drag_value)
                diffs.append((delta, cand_id, metrics.drag_value))

            diffs.sort(key=lambda x: x[0])
            for delta, cand_id, drag_value in diffs[:neighbor_k]:
                neighbors.append(
                    NeighborRecord(
                        design_id=cand_id,
                        drag_value=float(drag_value),
                        delta_cd=float(delta),
                    )
                )

        return SimulationOutput(records=records, neighbors=neighbors)
