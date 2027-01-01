import http.client
import json
import sys
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from pipeline import checks, labelling, manifest, matching
from pipeline.common import ROOT, load_chapters, load_config, load_places, load_videos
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
    ("LHS-01-03", "the_hive"), ("ABS-02-01", "gaia"), ("ABN-B4B-10", "academic_building_north"), ("LT19A", None),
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


def test_private_photo_labels_exist_in_place_list():
    from pipeline import photos
    doc = yaml.safe_load((ROOT / "labels" / "private_photos.yaml").read_text(encoding="utf-8"))
    places = load_places()
    labels = [*doc["folders"].values(), *(lab for lab, _ in photos.exceptions(doc).values() if lab not in ("keep", "skip"))]
    assert len(doc["folders"]) == 150
    for label in labels:
        photos.split_label(label, places)
    with pytest.raises(ValueError):
        photos.split_label("gaia/no_such_zone", places)


def test_photo_groups_and_holdout_never_split_a_group():
    from pipeline import photos
    v = np.eye(6, dtype=np.float32)
    v[1] = v[0]                                   # same scene
    g = photos.groups(v, [None, None, "day", "day", None, None], 0.8)
    assert g[0] == g[1] and g[2] == g[3] and len(set(g)) == 4
    df = pd.DataFrame({"place_id": ["a"] * 20 + ["b"] * 2 + ["a", "b"], "group": [i // 2 for i in range(20)] + [50, 51, 99, 99]})
    held = photos.holdout(df, 0.2, 4)
    assert 0 < held.sum() <= 5 and not held[df["place_id"] == "b"].any() and not held[22:].any()
    assert (df.assign(h=held).groupby("group")["h"].nunique() == 1).all()


def test_keep_overrides_photo_type_but_not_people():
    from pipeline import photos
    cfg = load_config()
    row = {"p_place": 0.01, "face_on_person_pct": 0, "person_pct": 0, "close_up_pct": 0, "blur_effect": 0.1}
    assert photos.reject_reason(row, "", cfg) == "not_a_place"
    assert photos.reject_reason(row, "keep", cfg) == ""
    assert photos.reject_reason({**row, "person_pct": 90}, "keep", cfg) == "people"
    assert photos.reject_reason({**row, "p_place": 0.9}, "skip", cfg) == "no_spot"


def test_verdict_and_top_places():
    cfg = dict(confident_min=.25, confident_lead=.03, not_ntu_below=.15)
    assert matching.verdict([.4, .2, .1], cfg) == "confident"
    assert matching.verdict([.4, .39, .1], cfg) == "not_sure"      # two places are equally likely
    assert matching.verdict([.2, .1, .1], cfg) == "not_sure"
    assert matching.verdict([.14, .01, .01], cfg) == "not_ntu"

    m = matching.Matcher.__new__(matching.Matcher)
    m.R = np.float32([[.1], [.9], [.5], [.8], [.3]])
    m.place = np.array(["a", "b", "c", "b", "d"])
    top = m.top(np.float32([1]), places=3, photos=1)
    assert [(p, h[0][0]) for p, _, h in top] == [("b", 1), ("c", 2), ("d", 4)]
    assert [i for i, _ in m.top(np.float32([1]), photos=3)[0][2]] == [1, 3]


@pytest.fixture
def page():
    """Start the photo page with a stand-in matcher; returns a function that sends one request."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import serve
    servers = []

    def start(share):
        matcher = SimpleNamespace(places={"a": {"name": "A", "parent": None}}, top=lambda v, **k: [("a", .5, [(0, .5)])],
                                  ref=pd.DataFrame([dict(zone="", image_path="config.yaml")]))
        cfg = dict(confident_min=.25, confident_lead=.03, not_ntu_below=.15)
        server = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.handler(matcher, None, cfg, share))
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def ask(method, path, body=None, **headers):
            c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
            c.request(method, path, body, headers)
            r = c.getresponse()
            return r.status, r.read(), r.headers
        return ask
    serve_describe, serve.describe = serve.describe, lambda model, images: [None]
    yield start, serve
    serve.describe = serve_describe
    for server in servers:
        server.shutdown()
        server.server_close()


def test_shared_page_needs_password_and_never_sends_ntu_photos(page):
    start, serve = page
    share = serve.Share()
    share.host = "x.trycloudflare.com"
    ask = start(share)
    image = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    host = {"Host": share.host, "Origin": f"https://{share.host}"}

    assert b'name="password"' in ask("GET", "/", **host)[1]
    assert ask("POST", "/api/match", image, **host)[0] == 401
    assert ask("POST", "/api/match", image, Cookie="findmyntu=wrong", **host)[0] == 401
    assert ask("POST", "/login", "password=wrong", **host)[0] == 401
    status, _, headers = ask("POST", "/login", f"password={share.password}", **host)
    assert status == 303
    cookie = headers["Set-Cookie"].split(";")[0]

    assert b'data-mode="shared"' in ask("GET", "/", Cookie=cookie, **host)[1]
    status, body, _ = ask("POST", "/api/match", image, Cookie=cookie, **host)
    assert status == 200 and json.loads(body)["places"][0]["photos"] == []
    assert ask("GET", "/ref/0", Cookie=cookie, **host)[0] == 404
    assert ask("GET", "/", Host="evil.test")[0] == 403
    assert ask("POST", "/api/match", image, Cookie=cookie, Host=share.host, Origin="https://evil.test")[0] == 403


def test_local_page_shows_photos_and_refuses_a_tunnel_address(page):
    ask = page[0](None)
    image = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    assert json.loads(ask("POST", "/api/match", image)[1])["places"][0]["photos"][0]["url"] == "/ref/0"
    assert ask("GET", "/ref/0")[0] == 200
    assert ask("GET", "/", Host="x.trycloudflare.com")[0] == 403


def _read(*lines):
    """Each line: text, or (text, left, top). Lines are 0.05 high and far apart unless placed."""
    from pipeline.common import load_shops
    from pipeline.text_evidence import TextRules
    items = []
    for i, x in enumerate(lines):
        t, left, top = x if isinstance(x, tuple) else (x, .1, .2 * i)
        items.append([t, .95, left, top, left + .2, top + .05])
    lines, strong, weak = TextRules(load_places(), load_shops()).read(items, .8)
    return [x["kind"] for x in lines], strong, weak


@pytest.mark.parametrize("lines, kinds, strong", [
    (["ABS-05-085"], ["strong"], "gaia"),
    (["CRESCENTHALL"], ["strong"], "crescent_hall"),                     # OCR drops spaces
    ([("SCHOOL OF", .1, .1), ("BIOLOGICAL", .1, .16), ("SCIENCES", .1, .22)], ["strong"] * 3, "sbs"),
    (["Hall 12"], ["strong"], "hall_12"),
    (["LECTURE HALL 3"], [""], None),
    (["Graduate Hall 1"], ["strong"], "graduate_hall_1"),
    (["THE ARC \u2192"], ["direction"], None),
    ([("THE ARC", .1, .1), ("\u2190", .35, .1)], ["direction", ""], None),
    (["\u2191\u2193", "ABS-05-085"], ["", "strong"], "gaia"),              # lift buttons
    (["To Pioneer Hall"], ["direction"], None),
    (["SPMS", "The Hive"], ["direction", "direction"], None),            # a sign that names several places
    (["NEC"], ["weak"], None),                                           # also a brand
    (["Starbucks"], ["weak"], None),
])
def test_text_evidence(lines, kinds, strong):
    got, places, _ = _read(*lines)
    assert got[:len(kinds)] == kinds
    assert strong in places if strong else not places
    assert "hall_1" not in places


def test_text_moves_places_but_needs_the_photo_to_be_confident():
    from pipeline.text_evidence import combine
    cfg = dict(confident_min=.25, confident_lead=.03, not_ntu_below=.15, text_strong=.15, text_weak=.02)
    places = {p: {"parent": "a" if p == "a_inside" else None} for p in ["a", "a_inside", "b", "c"]}
    ask = lambda photo, strong=(), weak=(): combine(photo, set(strong), set(weak), places, cfg)
    assert ask({"a": .26, "b": .25}, "a") == ("confident", ["a", "b"])
    assert ask({"a": .26, "b": .25}, "b") == ("not_sure", ["b", "a"])     # text and photo disagree
    assert ask({"a": .5, "b": .2}, "b")[0] == "not_sure"
    assert ask({"a": .5, "a_inside": .2}, ["a_inside"]) == ("confident", ["a", "a_inside"])
    assert ask({"a": .1, "b": .05}, "b") == ("not_sure", ["b", "a"])
    assert ask({"a": .1, "b": .09}, weak="b") == ("not_ntu", ["b", "a"])  # a shop never overrules "not in NTU"
    assert ask({"a": .2, "b": .1}, "c")[1][0] == "a" and "c" in ask({"a": .2, "b": .1}, "c")[1]


def test_page_shows_the_text_and_what_it_was_used_for(page):
    from concurrent.futures import Future
    from pipeline.common import load_shops
    from pipeline.text_evidence import TextRules
    start, serve = page
    places = {"a": {"name": "Alpha House", "aliases": [], "parent": None}}
    done = Future()
    done.set_result([["ALPHA HOUSE", .99, .1, .1, .3, .2], ["blurry", .3, .1, .5, .3, .6]])
    reader = SimpleNamespace(rules=TextRules(places, load_shops()), start=lambda im: done)
    matcher = SimpleNamespace(places=places, top=lambda v, **k: [("a", .2, [(0, .2)])], ref=pd.DataFrame([dict(zone="")]))
    cfg = load_config()["matching"]
    image = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    out = serve.answer(matcher, None, threading.Lock(), cfg, image, reader=reader)
    assert out["text"] == [{"text": "ALPHA HOUSE", "kind": "strong", "places": ["Alpha House"]}]
    assert out["verdict"] == "confident" and out["places"][0]["score"] == .2
    assert serve.answer(matcher, None, threading.Lock(), cfg, image)["verdict"] == "not_sure"


def compare_trained():
    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_trained
    return compare_trained


def test_trained_scores_on_another_scale_get_matching_cutoffs():
    c, rng = compare_trained(), np.random.default_rng(1)
    now, other = rng.random((400, 5)).astype(np.float32) * .3, rng.random((200, 5)).astype(np.float32) * .2
    right = now.argmax(1) == 0
    cfg = dict(not_ntu_below=.15, confident_min=.25, confident_lead=.03, text_strong=.15, text_weak=.02, text_min_score=.8)
    new = c.choose_cutoffs(now * 2 + .1, right, other * 2 + .1, now, right, other, cfg)
    assert ((other * 2 + .1).max(1) < new["not_ntu_below"]).mean() >= (other.max(1) < .15).mean()
    assert new["text_strong"] == pytest.approx(.3, rel=1e-3) and new["text_min_score"] == .8

    def wrong_share(s, k):
        a, b = c.top_two(s)
        sure = (a >= k["confident_min"]) & (b >= k["confident_lead"])
        return (~right[sure]).mean() if sure.any() else 0
    assert wrong_share(now * 2 + .1, new) <= wrong_share(now, cfg)


def test_change_counts_scenes_not_photos():
    c = compare_trained()
    old, new = np.zeros(40, bool), np.r_[np.ones(20, bool), np.zeros(20, bool)]
    d, low, high = c.difference(old, new, np.r_[np.zeros(20), np.arange(1, 21)])
    assert d == .5 and low == 0            # all the gain comes from one scene, so it may be chance
    assert c.difference(old, new, np.arange(40))[1] > .3


@pytest.mark.parametrize("name", ["train_classifier.ipynb", "train_classifier_all.ipynb"])
def test_kaggle_notebook_is_valid_and_has_no_output(name):
    cells = json.loads((ROOT / "kaggle" / name).read_text(encoding="utf-8"))["cells"]
    for c in cells:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), c["id"], "exec")
            assert c["outputs"] == []


def _noise(seed):
    """A picture with plenty of change everywhere but no straight seam."""
    return cv2.GaussianBlur(np.random.default_rng(seed).integers(0, 256, (300, 300, 3), np.uint8), (0, 0), 9) // 3 + 60 * seed


def test_collage_is_split_into_its_pictures_and_a_single_photo_is_not():
    from pipeline.collage import panels
    a, b, c, d = (_noise(i) for i in range(4))
    assert panels(a) == []
    boxes = panels(np.vstack([np.hstack([a, c]), np.hstack([d, b])]))
    assert len(boxes) == 4
    for x0, y0, x1, y1 in boxes:
        assert x0 // 300 == (x1 - 1) // 300 and y0 // 300 == (y1 - 1) // 300       # never across a seam
        assert (x1 - x0) * (y1 - y0) > .9 * 300 * 300


def test_squares_match_only_when_each_is_the_others_closest():
    from pipeline.details import match_score
    sim = np.array([[.9, .1], [.8, .2]])           # both squares prefer the first one, which prefers square 0
    assert match_score(sim, np.array([.5, 1.]), .65) == .5
    assert match_score(sim, np.array([.5, 1.]), .95) == 0


def test_collage_answer_comes_from_its_ntu_picture(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import serve
    places = {k: {"name": k.upper(), "parent": None} for k in "abc"}
    scores = {0: [("c", .05), ("a", .04), ("b", .03)], 1: [("c", .1), ("a", .05), ("b", .05)],
              2: [("a", .5), ("b", .1), ("c", .1)], 3: [("b", .3), ("a", .1), ("c", .1)]}
    matcher = SimpleNamespace(places=places, ref=pd.DataFrame([dict(zone="")]),
                              top=lambda v, **k: [(p, s, [(0, s)]) for p, s in scores[int(v)]])
    monkeypatch.setattr(serve, "panels", lambda im: [(0, 0, 4, 4), (4, 0, 8, 4), (0, 4, 4, 8)])
    monkeypatch.setattr(serve, "look", lambda images, model: (np.arange(len(images)),) * 3)
    data = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    out = serve.answer(matcher, None, threading.Lock(), load_config()["matching"], data, details=object())
    assert (out["verdict"], out["places"][0]["name"]) == ("confident", "A")
    assert out["collage"] == {"pictures": 3, "others": [{"name": "B", "score": .3}]}


def test_part_of_a_rejected_photo_can_still_be_found(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import serve
    matcher = SimpleNamespace(places={k: {"name": k.upper(), "parent": None} for k in "ab"}, ref=pd.DataFrame([dict(zone="")]),
                              top=lambda v, **k: [("a", .5, [(0, .5)]), ("b", .1, [(0, .1)])] if v == 9 else [("b", .05, [(0, .05)]), ("a", .04, [(0, .04)])])
    monkeypatch.setattr(serve, "panels", lambda im: [])
    monkeypatch.setattr(serve, "look", lambda images, model: (np.arange(len(images)) + (len(images) > 1),) * 3)
    data = cv2.imencode(".png", np.zeros((9, 9, 3), np.uint8))[1].tobytes()
    out = serve.answer(matcher, None, threading.Lock(), load_config()["matching"], data, details=object())
    assert (out["verdict"], out["places"][0]["name"], out["collage"]) == ("confident", "A", {"pictures": 0, "others": []})


def test_user_confirmed_seconds_overrule_the_segment():
    assert labelling.confirmed(5, "090", {"confirmed": [{"t": [4, 42], "yaw": "090", "place": "shhk"}]})
    assert not labelling.confirmed(5, "180", {"confirmed": [{"t": [4, 42], "yaw": "090", "place": "shhk"}]})
