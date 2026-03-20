from pathlib import Path

from aero_agents.data import build_design_table


def test_build_design_table_tracks_missing_and_dropped(tmp_path: Path) -> None:
    drag = tmp_path / "drag.csv"
    area = tmp_path / "area.csv"
    train = tmp_path / "train.txt"
    val = tmp_path / "val.txt"
    test = tmp_path / "test.txt"

    drag.write_text("ID,Drag_Value\nA_A_WWC_WM_001,0.2\nA_A_WWC_WM_002,0.3\n", encoding="utf-8")
    area.write_text("Car Design,Frontal Area (m²)\nA_A_WWC_WM_001,2.0\nA_A_WWC_WM_999,9.9\n", encoding="utf-8")
    train.write_text("A_A_WWC_WM_001\n", encoding="utf-8")
    val.write_text("A_A_WWC_WM_002\n", encoding="utf-8")
    test.write_text("", encoding="utf-8")

    result = build_design_table(drag, area, train, val, test)

    assert len(result.table) == 2
    assert result.table["A_A_WWC_WM_001"].frontal_area == 2.0
    assert result.table["A_A_WWC_WM_002"].frontal_area is None
    assert result.missing_area_ids == ["A_A_WWC_WM_002"]
    assert result.dropped_ids == ["A_A_WWC_WM_999"]
