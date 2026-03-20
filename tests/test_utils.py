from aero_agents.utils import parse_design_id_from_name


def test_parse_design_id_from_plain_name() -> None:
    assert parse_design_id_from_name("F_D_WM_WW_0001.png") == "F_D_WM_WW_0001"


def test_parse_design_id_from_clipasso_name() -> None:
    got = parse_design_id_from_name("matched_sketches-CLIPasso_25strokes_seed0/E_S_WWC_WM_005_25strokes_seed0.png")
    assert got == "E_S_WWC_WM_005"


def test_parse_design_id_rejects_invalid() -> None:
    assert parse_design_id_from_name("random_file.png") is None
