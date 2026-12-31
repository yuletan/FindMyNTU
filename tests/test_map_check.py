import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from map_check import judge, xy  # noqa: E402


def test_one_degree_step_is_about_111_km():
    (x1, y1), (x2, y2) = xy(1.344, 103.682), xy(1.345, 103.683)
    assert 110 < y2 - y1 < 112 and 110 < x2 - x1 < 112


def test_speed_verdicts():
    assert judge(1.2, 0) == "ok"
    assert judge(8, 1) == "too fast to walk: there is a cut"
    assert "sped up" in judge(8, 0)
