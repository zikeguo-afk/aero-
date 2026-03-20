from __future__ import annotations

from typing import List

from ..schemas import MeshingPlanOutput


class MeshingPlanAgent:
    """Plan-only meshing agent.

    Generates an actionable OpenFOAM execution template without running mesh/CFD.
    """

    def run(self, design_ids: List[str]) -> MeshingPlanOutput:
        target = design_ids[0] if design_ids else "<design_id>"
        steps = [
            f"Prepare STL for {target} and verify watertight geometry.",
            "Create OpenFOAM case directory and baseline blockMeshDict domain.",
            "Configure snappyHexMesh surface and region refinement settings.",
            "Run blockMesh, snappyHexMesh, and checkMesh in sequence.",
            "Inspect wake-region resolution and non-orthogonality statistics.",
            "Iteratively refine layers/regions until checkMesh thresholds are met.",
            "Run solver (e.g., simpleFoam) only after mesh-quality gates pass.",
        ]

        templates = [
            "cp -r $CASE_TEMPLATE $CASE_DIR",
            "surfaceCheck constant/triSurface/<design>.stl",
            "blockMesh -case $CASE_DIR",
            "snappyHexMesh -overwrite -case $CASE_DIR",
            "checkMesh -case $CASE_DIR | tee logs/checkMesh.log",
            "decomposePar -case $CASE_DIR",
            "mpirun -np 128 simpleFoam -parallel -case $CASE_DIR",
            "reconstructPar -case $CASE_DIR",
        ]

        return MeshingPlanOutput(
            status="plan_only",
            recommended_steps=steps,
            openfoam_templates=templates,
            blocked_by=["3d_mesh_unavailable"],
        )
