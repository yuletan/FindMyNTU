import pandas as pd
import pytest

from pipeline import checks, manifest
from pipeline.common import load_chapters, load_places, load_videos
from pipeline.signs import find_room_codes, place_for_code


@pytest.mark.parametrize("text,codes", [
    ("LT19A", ["LT19A"]),
    ("LHS-TR+15", ["LHS", "TR+15"]),
    ("Room N3-02c-98", ["N3-02C-98"]),
    ("S4.1-B3-01", ["S4.1-B3-01"]),
    ("SS3-B2-10 NS3-03-01", ["SS3-B2-10", "NS3-03-01"]),
    ("ABN-B4b-10 LHS-01-03", ["ABN-B4B-10", "LHS-01-03"]),
    ("RESULT2 SALT12 ALHS N3-1234 HN3-02", []),
])
def test_room_codes_match_whole_tokens(text, codes):
    assert find_room_codes(text) == codes


@pytest.mark.parametrize("code,place", [
    ("N3-02C-98", "north_spine"), ("N1.2-B3-01", "cceb"), ("N1-01A-29", "north_spine"),
    ("SS3-B2-10", "lee_kong_chian_lt"), ("SS3-B2-11", "south_spine"), ("S2.1-B2-05", "south_spine"),
    ("LHS-01-03", "the_hive"), ("ABS-02-01", "gaia"), ("ABN-B4B-10", None), ("LT19A", None),
])
def test_place_for_code(code, place):
    assert place_for_code(code, load_places()) == place


def test_project_files_load():
    places, videos, chapters = load_places(), load_videos(), load_chapters()
    assert {"the_hive", "gaia", "north_spine"} <= set(places)
    assert list(videos) == list(chapters) == [f"{i:02d}" for i in range(1, 25)]
    assert chapters["11"][1] == (22, "Level 1")


def rows(*items):
    return pd.DataFrame([dict(frame_path=f"f{i}.jpg", video_id="01", timestamp_sec=str(t), place_id=p,
                              human_verified=str(h)) for i, (t, p, h) in enumerate(items)])


def test_merge_keeps_human_labels_and_unmentioned_rows(tmp_path):
    old = rows((0, "gaia", True), (1, "gaia", False), (2, "the_arc", True))
    new = rows((0, "the_hive", False), (1, "the_hive", False))
    path = tmp_path / "m.csv"
    manifest.save(manifest.merge(old, new), path)
    out = manifest.load(path)
    assert list(out["place_id"]) == ["gaia", "the_hive", "the_arc"]
    assert list(out["human_verified"]) == ["True", "False", "True"]
    assert set(out["video_id"]) == {"01"}   # leading zero survives the CSV


def test_jump_check():
    fast = rows((0, "the_hive", 0), (4, "north_spine", 0), (8, "the_hive", 0))
    slow = rows((0, "the_hive", 0), (60, "north_spine", 0), (120, "the_hive", 0))
    assert len(checks.impossible_jumps(fast, 10)) == 1
    assert checks.impossible_jumps(slow, 10) == []


def test_other_checks(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x.jpg").touch()
    df = rows((0, "the_hive", 0), (1, "nowhere", 0))
    assert len(checks.files_match_rows(df, tmp_path, "data")) == 3
    assert len(checks.places_exist(df, load_places())) == 1
    assert len(checks.dominant_places(df, 0.3)) == 2
    seg = pd.DataFrame([dict(segment_id="a", start_sec=0, end_sec=200, place_id="gaia", anchor_count=1),
                        dict(segment_id="b", start_sec=0, end_sec=200, place_id="gaia", anchor_count=3)])
    assert checks.long_single_anchor(seg, 180) == ["segment over 180s on one anchor: a"]
