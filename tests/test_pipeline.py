import pandas as pd
import pytest

from pipeline import checks, labelling, manifest
from pipeline.common import load_chapters, load_config, load_places, load_videos
from pipeline.extract import frame_name, in_ranges
from pipeline.filtering import decide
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


FILTER = dict(black_max_luma=16, flat_max_contrast=8, max_face_pct=10, max_person_pct=35, max_close_up_pct=35,
              min_edge_pct=0.5, blur_percentile=20, blur_effect_max=0.45, phash_max_distance=8, face_needs_person=False)


def frames(*changes):
    base = dict(yaw="", luma=100, contrast=50, sharpness=500, blur_effect=0.2, person_pct=0, face_pct=0,
                face_on_person_pct=0, close_up_pct=0, edge_pct=10)
    # Hashes that differ in all 64 bits, alternating, so frames are not duplicates unless a test says so.
    return pd.DataFrame([{**base, "name": f"{i}.jpg", "sec": i, "phash": ("0" if i % 2 else "f") * 16, **c}
                         for i, c in enumerate(changes)])


def test_decide_reasons():
    df = frames({}, {"luma": 5}, {"face_pct": 11}, {"person_pct": 36}, {"close_up_pct": 36}, {"edge_pct": 0.1})
    assert list(decide(df, FILTER)) == ["", "blank", "face", "people", "close_up", "no_detail"]


def test_decide_blur_needs_both_measures():
    sharp = [{}] * 8
    assert decide(frames(*sharp, {"sharpness": 5, "blur_effect": 0.6}), FILTER).iloc[-1] == "blur"
    assert decide(frames(*sharp, {"sharpness": 5, "blur_effect": 0.3}), FILTER).iloc[-1] == ""
    assert decide(frames(*sharp, {"blur_effect": 0.6}), FILTER).iloc[-1] == ""


def test_decide_keeps_the_sharpest_duplicate_of_each_view():
    same = "0" * 16
    df = frames({"phash": same}, {"phash": same, "sharpness": 900}, {"phash": same}, {"phash": same, "yaw": "090"})
    assert list(decide(df, FILTER)) == ["duplicate", "", "duplicate", ""]


def test_face_switch_ignores_faces_that_are_not_on_a_person():
    df = frames({"face_pct": 20}, {"face_pct": 20, "face_on_person_pct": 20})
    assert list(decide(df, FILTER)) == ["face", "face"]
    assert list(decide(df, {**FILTER, "face_needs_person": True})) == ["", "face"]


def test_frame_names_and_skip_ranges():
    video = dict(video_id="09", upload_date="2019-08-05")
    assert frame_name(video, 7) == "2019_v09_00007s.jpg"
    assert frame_name(video, 7, 90) == "2019_v09_00007s_yaw090.jpg"
    assert [in_ranges(s, [[10, 20]]) for s in (9, 10, 19, 20)] == [False, True, True, False]


# --- labelling -------------------------------------------------------------------------------------------------

LABEL_CFG = {"propagate_max_sec": 60, "speech_window_sec": 10}


def _timeline(why, cuts=(), t=(0, 100), **extra):
    return {"cuts": list(cuts), "signs": [], "segments": [{"t": list(t), "place": "gaia", "why": why, "see": "x"}], **extra}


def _source(sec, *args, **kw):
    tl = _timeline(*args, **kw)
    return labelling.label_source(sec, tl["segments"][0], tl, LABEL_CFG)


def test_sign_is_high_only_while_it_is_visible_then_propagates_for_60_seconds():
    why = [[[10, 12], "sign", "NBS"]]
    assert [_source(s, why) for s in (11, 13, 72, 73)] == ["sign", "propagated", "propagated", None]


def test_evidence_stops_at_a_cut_unless_chapter_or_whole_video():
    assert _source(20, [[10, "sign", "NBS"]], cuts=[15.5]) is None
    assert _source(15, [[10, "sign", "NBS"]], cuts=[15.5]) == "propagated"
    assert _source(20, [[10, "chapter", "Gaia"]], cuts=[15.5]) == "chapter"
    assert _source(20, [[10, "sign", "NBS"]], cuts=[15.5], whole_video="Gaia tour") == "propagated"


def test_chapter_never_reaches_backwards_and_landmark_is_never_a_sign():
    assert _source(9, [[10, "chapter", "Gaia"]]) is None
    assert _source(10, [[10, "landmark", "library next door"]]) == "propagated"


def test_problems_reports_gaps_missing_evidence_and_bad_places():
    places = {"gaia": {"zones": ["interior"]}}
    ok = _timeline([[30, "sign", "NBS"]], t=(0, 90))
    assert labelling.problems("01", ok, places, LABEL_CFG, 90) == []
    assert "no evidence" in labelling.problems("01", _timeline([[10, "sign", "NBS"]]), places, LABEL_CFG, 100)[0]
    assert "ends at" in labelling.problems("01", ok, places, LABEL_CFG, 95)[0]
    assert any("not in places" in p for p in labelling.problems("01", ok, {}, LABEL_CFG, 90))


def test_blank_frame_is_unknown_whatever_the_segment_says():
    tl = _timeline([[10, "sign", "NBS"]])
    row = labelling.label_frame(10, "blank", tl["segments"][0], "01_s001", tl, LABEL_CFG)
    assert (row["place_id"], row["label_source"], row["label_confidence"]) == ("unknown", "", "")


@pytest.mark.parametrize("vid", ["01", "09", "11", "17"])
def test_committed_timelines_follow_the_rules(vid):
    tl = labelling.load_timeline(vid)
    last = tl["segments"][-1]["t"][1]
    assert labelling.problems(vid, tl, load_places(), load_config()["labelling"], last) == []
