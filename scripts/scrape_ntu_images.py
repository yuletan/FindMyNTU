"""Collect candidate NTU photos from Bing Images and Baidu Images for local reference use.

  python -X utf8 scripts/scrape_ntu_images.py --group low     # places with fewer than 10 train images
  python -X utf8 scripts/scrape_ntu_images.py --group mid     # 10 to 31 train images
  python -X utf8 scripts/scrape_ntu_images.py --group rest    # other non-dominant places, 1 query each
  python -X utf8 scripts/scrape_ntu_images.py --places hall_8,canteen_16 --group all

Photos, URLs and titles stay local in data/scraped_ntu/ (git-ignored). Every downloaded file is
listed in data/scraped_ntu/candidates.csv. Rerunning skips anything already in that file.
Google Images answered with a captcha from this network; Bing has very little niche NTU coverage
and mostly returns unrelated junk for sparse places; Baidu carries most of the usable results.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
import yaml
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT  # noqa: E402

OUT = ROOT / "data" / "scraped_ntu"
RAW = OUT / "raw"
MANIFEST = OUT / "candidates.csv"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/126.0.0.0 Safari/537.36")
COLS = ["candidate_id", "place_id", "query", "engine", "title", "page_url", "image_url", "thumb_url",
        "file", "width", "height", "bytes", "status", "note"]
MAX_PER_QUERY = 15
MAX_PER_PLACE_ENGINE = 30

# Hand-picked search terms, beyond the names and aliases in places.yaml.
EXTRA = {
    "the_hive": {"bing": ["NTU The Hive Singapore"], "baidu": ["南洋理工大学 小笼包", "南洋理工大学 The Hive", "南洋理工大学 学习中心"]},
    "gaia": {"bing": ["NTU Gaia Singapore"], "baidu": ["南洋理工大学 Gaia", "南洋理工大学 南洋商学院"]},
    "north_spine": {"bing": ["NTU North Spine Plaza"], "baidu": ["南洋理工大学 North Spine", "南洋理工大学 北区"]},
    "south_spine": {"bing": ["NTU South Spine Singapore"], "baidu": ["南洋理工大学 South Spine"]},
    "lwn_library": {"bing": ["NTU Lee Wee Nam Library"], "baidu": ["南洋理工大学 李伟南图书馆"]},
    "yunnan_garden": {"bing": ["NTU Yunnan Garden"], "baidu": ["南洋理工大学 云南园"]},
    "nanyang_lake": {"bing": ["NTU Nanyang Lake"], "baidu": ["南洋理工大学 南洋湖", "南洋理工大学 南大湖"]},
    "chinese_heritage_centre": {"bing": ["NTU Chinese Heritage Centre"], "baidu": ["南洋理工大学 华裔馆"]},
    "adm": {"bing": ["NTU School of Art Design and Media building"], "baidu": ["南洋理工大学 艺术设计媒体学院", "南洋理工大学 ADM"]},
    "nanyang_auditorium": {"bing": ["NTU Nanyang Auditorium"], "baidu": ["南洋理工大学 南洋礼堂"]},
    "sports_recreation_centre": {"bing": ["NTU Sports and Recreation Centre"], "baidu": ["南洋理工大学 体育馆", "南洋理工大学 SRC"]},
    "nie": {"bing": ["NTU National Institute of Education"], "baidu": ["南洋理工大学 教育学院", "南洋理工大学 NIE"]},
    "exam_hall_c": {"bing": ["NTU Examination Hall C"], "baidu": ["南洋理工大学 考场"]},
    "tan_chin_tuan_lt": {"bing": ["NTU Tan Chin Tuan Lecture Theatre"], "baidu": ["南洋理工大学 陈振传讲堂", "南洋理工大学 Tan Chin Tuan Lecture Theatre"]},
    "lee_kong_chian_lt": {"bing": ["NTU Lee Kong Chian Lecture Theatre"], "baidu": ["南洋理工大学 李光前讲堂", "南洋理工大学 Lee Kong Chian Lecture Theatre"]},
    "cavr": {"bing": ["NTU Centre for Augmented and Virtual Reality"], "baidu": ["南洋理工大学 CAVR"]},
    "eee": {"bing": ["NTU School of Electrical and Electronic Engineering"], "baidu": ["南洋理工大学 电气与电子工程学院", "南洋理工大学 EEE"]},
    "cee": {"bing": ["NTU School of Civil and Environmental Engineering"], "baidu": ["南洋理工大学 土木与环境工程学院", "南洋理工大学 CEE"]},
    "computer_science": {"bing": ["NTU College of Computing and Data Science", "NTU School of Computer Science and Engineering"], "baidu": ["南洋理工大学 计算机学院", "南洋理工大学 CCDS"]},
    "spms": {"bing": ["NTU School of Physical and Mathematical Sciences"], "baidu": ["南洋理工大学 数理学院", "南洋理工大学 SPMS"]},
    "cceb": {"bing": ["NTU School of Chemistry Chemical Engineering and Biotechnology", "NTU CCEB"], "baidu": ["南洋理工大学 化学化工与生物技术学院", "南洋理工大学 CCEB"]},
    "cceb_nanyang_link": {"bing": ["NTU CCEB Nanyang Link"], "baidu": ["南洋理工大学 21 Nanyang Link"]},
    "sbs": {"bing": ["NTU School of Biological Sciences"], "baidu": ["南洋理工大学 生物科学学院", "南洋理工大学 SBS"]},
    "mse": {"bing": ["NTU School of Materials Science and Engineering"], "baidu": ["南洋理工大学 材料科学与工程学院", "南洋理工大学 MSE"]},
    "wkwsci": {"bing": ["NTU Wee Kim Wee School of Communication and Information"], "baidu": ["南洋理工大学 黄金辉传播与信息学院", "南洋理工大学 WKWSCI"]},
    "shhk": {"bing": ["NTU Singapore Hokkien Huay Kuan Building"], "baidu": ["南洋理工大学 福建会馆", "南洋理工大学 人文社科学院"]},
    "asian_school_environment": {"bing": ["NTU Asian School of the Environment", "Earth Observatory of Singapore building"], "baidu": ["南洋理工大学 亚洲环境学院", "新加坡地球观测研究所"]},
    "experimental_medicine": {"bing": ["NTU Experimental Medicine Building", "NTU LKCMedicine building"], "baidu": ["南洋理工大学 李光前医学院", "南洋理工大学 实验医学楼"]},
    "rsis": {"bing": ["NTU S. Rajaratnam School of International Studies"], "baidu": ["南洋理工大学 拉惹勒南国际关系学院"]},
    "rtp": {"bing": ["NTU Research Techno Plaza"], "baidu": ["南洋理工大学 Research Techno Plaza"]},
    "simtech": {"bing": ["Singapore Institute of Manufacturing Technology"], "baidu": ["新加坡制造技术研究院", "南洋理工大学 SIMTech"]},
    "ntuitive": {"bing": ["NTUitive NTU"], "baidu": ["南洋理工大学 NTUitive", "南洋理工大学 创新中心"]},
    "nanyang_executive_centre": {"bing": ["NTU Nanyang Executive Centre"], "baidu": ["南洋理工大学 南洋高级培训中心"]},
    "admin_building": {"bing": ["NTU Administration Building"], "baidu": ["南洋理工大学 行政楼"]},
    "academic_building_north": {"bing": ["NTU Academic Building North", "TUM Asia NTU"], "baidu": ["南洋理工大学 北楼", "南洋理工大学 TUM Asia"]},
    "the_arc": {"bing": ["NTU The Arc Learning Hub North"], "baidu": ["南洋理工大学 The Arc", "南洋理工大学 学习中心"]},
    "maple_residences": {"bing": ["NTU Maple Residences"], "baidu": ["南洋理工大学 Maple Residences", "南洋理工大学 宿舍 Maple"]},
    "crescent_hall": {"bing": ["NTU Crescent Hall"], "baidu": ["南洋理工大学 Crescent Hall", "南洋理工大学 宿舍 Crescent Hall"]},
    "pioneer_hall": {"bing": ["NTU Pioneer Hall"], "baidu": ["南洋理工大学 Pioneer Hall", "南洋理工大学 宿舍 Pioneer Hall"]},
    "nanyang_crescent_halls": {"bing": ["NTU Nanyang Crescent Halls"], "baidu": ["南洋理工大学 Nanyang Crescent Halls"]},
    "graduate_hall_1": {"bing": ["NTU Graduate Hall 1"], "baidu": ["南洋理工大学 Graduate Hall 1", "南洋理工大学 研究生宿舍"]},
    "graduate_hall_2": {"bing": ["NTU Graduate Hall 2"], "baidu": ["南洋理工大学 Graduate Hall 2"]},
    "university_health_service": {"bing": ["NTU University Health Service"], "baidu": ["南洋理工大学 医疗中心"]},
    "man_le_restaurant": {"bing": ["NTU Man Le Restaurant"], "baidu": ["南洋理工大学 Man Le"]},
    "nanyang_musollah": {"bing": ["NTU musollah"], "baidu": ["南洋理工大学 祈祷室"]},
    "learning_vision": {"bing": ["NTU Learning Vision childcare"], "baidu": ["南洋理工大学 Learning Vision"]},
    "andes_by_astons": {"bing": ["NTU Andes by Astons"], "baidu": ["南洋理工大学 ANDES ASTONS"]},
    "bus_stop_academic_bldg_sth": {"bing": ["NTU Academic Building South bus stop"], "baidu": []},
    "bus_stop_hall_2": {"bing": ["NTU Hall 2 bus stop"], "baidu": []},
    "bus_stop_nie_blk_2": {"bing": ["NTU NIE Blk 2 bus stop"], "baidu": []},
    "bus_stop_blk_41": {"bing": ["NTU Blk 41 bus stop"], "baidu": []},
}

HALL_NAMES = {f"hall_{i}": f"Hall {i}" for i in range(1, 17)} | {
    "crescent_hall": "Crescent Hall", "pioneer_hall": "Pioneer Hall",
    "graduate_hall_1": "Graduate Hall 1", "graduate_hall_2": "Graduate Hall 2",
    "maple_residences": "Maple Residences", "nanyang_crescent_halls": "Nanyang Crescent Halls",
}
CANTEENS = {f"canteen_{i}": f"Canteen {i}" for i in (1, 2, 4, 9, 11, 14, 16)}

# Official NTU pages, used as an independent, precisely labelled image source.
_ACC = "https://www.ntu.edu.sg/life-at-ntu/accommodation"
_UNDER, _GRAD = _ACC + "/undergraduate-housing/detail/", _ACC + "/graduate-housing/detail/"
OFFICIAL_PAGES = {f"hall_{i}": [_UNDER + f"hall-{i}"] for i in range(1, 17)}
OFFICIAL_PAGES.update({
    "crescent_hall": [_UNDER + "crescent-hall"],
    "pioneer_hall": [_UNDER + "pioneer-hall"],
    "graduate_hall_1": [_GRAD + "graduate-hall-1"],
    "graduate_hall_2": [_GRAD + "graduate-hall-2"],
    "north_hill": [_UNDER + f"{x}-hall" for x in ("binjai", "tanjong", "banyan")],
    "nanyang_crescent_halls": [_UNDER + f"{x}-hall" for x in ("saraca", "tamarind")],
    "sports_recreation_centre": ["https://www.ntu.edu.sg/life-at-ntu/recreational-spaces-facilities/sports-recreation-centre"],
    "nanyang_auditorium": ["https://www.ntu.edu.sg/life-at-ntu/recreational-spaces-facilities/nanyang-auditorium"],
})


def load_inputs():
    places = {p["place_id"]: p for p in yaml.safe_load((ROOT / "places.yaml").read_text(encoding="utf-8"))["places"]}
    d = pd.read_csv(ROOT / "data/work/training_manifest.csv", dtype=str, keep_default_na=False)
    counts = d[d["use"] == "train"]["place_id"].value_counts().to_dict()
    return places, counts


def name_variants(p):
    names = [p["name"]] + list(p.get("aliases") or [])
    out = []
    for n in names:
        if re.search(r"[A-Za-z]", n) and n.strip().casefold() not in {x.casefold() for x in out}:
            out.append(n.strip())
    return out


def zh_aliases(p):
    return [n for n in [p["name"], *(p.get("aliases") or [])] if re.search(r"[\u4e00-\u9fff]", n)]


def build_plan(places, counts, group, wanted=None):
    plan = []
    for pid, p in places.items():
        n = counts.get(pid, 0)
        if wanted and pid not in wanted:
            continue
        if not wanted:
            if pid in ("gaia", "north_spine", "the_hive", "south_spine"):
                continue
            if group == "low" and n >= 10:
                continue
            if group == "mid" and not 10 <= n <= 31:
                continue
            if group == "rest" and n <= 31:
                continue
        extra = EXTRA.get(pid, {})
        names = name_variants(p)
        bing_q = list(extra.get("bing", []))
        baidu_q = list(extra.get("baidu", []))
        if names and not bing_q:
            bing_q.append(f"NTU {names[0]}")
        if names:
            for nm in names[:2]:
                baidu_q.append(f"南洋理工大学 {nm}")
        if pid in HALL_NAMES:
            short = HALL_NAMES[pid]
            baidu_q.insert(0, f"南洋理工大学 宿舍 {short}")
            bing_q.append(f"NTU Hall of Residence {short.split()[-1]}" if short.startswith("Hall ") else f"NTU {short}")
            if pid == "hall_7":
                bing_q.append("NTU Former Hall of Residence 7")
        if pid in CANTEENS:
            short = CANTEENS[pid]
            baidu_q.insert(0, f"南洋理工大学 食堂 {short}")
        for z in zh_aliases(p):
            baidu_q.append(f"南洋理工大学 {z}")
        if group == "low":
            b, a = 2, 3
        elif group == "mid":
            b, a = 1, 2
        else:
            b, a = 1, 1
        for url in OFFICIAL_PAGES.get(pid, []):
            plan.append({"place_id": pid, "engine": "official", "query": url})
        if not wanted:
            for q in list(dict.fromkeys(bing_q))[:b]:
                plan.append({"place_id": pid, "engine": "bing", "query": q})
            for q in list(dict.fromkeys(baidu_q))[:a]:
                plan.append({"place_id": pid, "engine": "baidu", "query": q})
        else:
            for q in dict.fromkeys(bing_q):
                plan.append({"place_id": pid, "engine": "bing", "query": q})
            for q in dict.fromkeys(baidu_q):
                plan.append({"place_id": pid, "engine": "baidu", "query": q})
    return plan


def place_tokens(pid, places):
    """Distinctive strings for this place, excluding the generic NTU words."""
    p = places[pid]
    toks = set()
    generic = {"ntu", "nanyang", "technological", "university", "singapore", "南洋", "理工", "大学"}
    for n in [p["name"], *(p.get("aliases") or [])]:
        s = n.casefold().strip()
        if not s:
            continue
        toks.add(s)
        if m := re.fullmatch(r"hall of residence (\d+)", s):
            toks.update({f"hall {m[1]}", f"hall{m[1]}", f"hall0{m[1]}"})
        if len(s) >= 3 and not any(g in s for g in ("ntu", "nanyang")):
            toks.add(s)
    if pid in HALL_NAMES:
        short = HALL_NAMES[pid].casefold()
        toks.update({short, short.replace(" ", "")})
    if pid in CANTEENS:
        toks.add(CANTEENS[pid].casefold())
    toks = {t for t in toks if t not in generic and len(t) >= 3}
    return toks


def relevant(pid, engine, title, page_url, places):
    text = f"{title} {page_url}".casefold()
    tokens = place_tokens(pid, places)
    if any(t in text for t in tokens):
        return True
    if engine == "baidu":
        return any(k in text for k in ("ntu", "nanyang", "南洋", "南大"))
    return False


def make_session():
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    s.get("https://www.bing.com/", timeout=25)
    return s


def bing_search(session, query):
    try:
        r = session.get("https://www.bing.com/images/search",
                        params={"q": query, "form": "HDRSC2", "first": 1}, timeout=25)
    except Exception as e:
        print("   bing error", repr(e)[:90])
        return []
    out, seen = [], set()
    for m in re.finditer(r'<a[^>]+class="iusc"[^>]+m="([^"]+)"', r.text) or re.finditer(r'm="(\{[^"]+\})"', r.text):
        try:
            d = json.loads(html.unescape(m.group(1)))
        except Exception:
            continue
        url = d.get("murl")
        if not url or url in seen:
            continue
        seen.add(url)
        out.append({"title": d.get("t") or "", "page_url": d.get("purl") or "",
                    "image_url": url, "thumb_url": d.get("turl") or ""})
    return out


def baidu_search(session, query):
    try:
        r = session.get("https://image.baidu.com/search/acjson",
                        params={"tn": "resultjson_com", "ipn": "rj", "word": query, "pn": 0, "rn": 30},
                        headers={"Referer": "https://image.baidu.com/"}, timeout=25)
        try:
            d = json.loads(r.text, strict=False)
        except json.JSONDecodeError:
            d = json.loads(re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', r.text), strict=False)
    except Exception as e:
        print("   baidu error", repr(e)[:90])
        return []
    out, seen = [], set()
    for x in d.get("data", []):
        if not isinstance(x, dict):
            continue
        ru = x.get("replaceUrl") or []
        obj = ru[0].get("ObjURL") if ru and isinstance(ru[0], dict) else ""
        mid = x.get("middleURL") or x.get("hoverURL") or x.get("thumbURL") or ""
        url = obj or mid
        if not url or url in seen:
            continue
        seen.add(url)
        title = html.unescape(re.sub(r"<[^>]+>", "", x.get("fromPageTitleEnc") or ""))
        out.append({"title": title, "page_url": x.get("fromURL") or x.get("fromURLHost") or "",
                    "image_url": url, "thumb_url": mid})
    return out


def official_search(session, url):
    try:
        r = session.get(url, timeout=25)
    except Exception as e:
        print("   official error", repr(e)[:90])
        return []
    if r.status_code != 200:
        print("   official http", r.status_code)
        return []
    tm = re.search(r"<title>([^<]+)</title>", r.text, re.I)
    page_title = html.unescape(tm.group(1)).strip() if tm else ""
    out, seen = [], set()
    for src in re.findall(r'(?:src|data-src|data-srcset|data-bg|content)="([^"]+)"', r.text, re.I):
        src = html.unescape(src).strip().split()[0] if src.strip() else ""
        if not re.search(r"\.(?:png|jpe?g|webp)(?:\?|$)", src, re.I):
            continue
        if any(k in src.lower() for k in ("resourcepackages", "white-dot", "logo", "icon", "sprite", "favicon")):
            continue
        absolute = urllib.parse.urljoin(r.url, src)
        if not absolute.startswith("https://www.ntu.edu.sg/"):
            continue
        canon = absolute.split("?")[0]
        if canon in seen:
            continue
        seen.add(canon)
        title = f"{page_title} | {canon.rsplit('/', 1)[-1]}"
        out.append({"title": title, "page_url": r.url, "image_url": absolute, "thumb_url": ""})
    return out


def candidate_id(engine, image_url):
    return hashlib.sha1(f"{engine}|{image_url}".encode()).hexdigest()[:16]


def fetch_one(job):
    row, referer, folder = job
    urls = [row["image_url"]]
    if row["engine"] == "baidu" and row.get("thumb_url"):
        urls = [row["thumb_url"], row["image_url"]]
    elif row.get("thumb_url") and row["thumb_url"] != row["image_url"]:
        urls.append(row["thumb_url"])
    for url in urls:
        try:
            r = requests.get(url, headers={"User-Agent": UA, "Referer": referer or url,
                                           "Accept": "image/avif,image/webp,image/*,*/*;q=0.8"},
                             timeout=(4, 8), stream=True)
            if r.status_code != 200:
                row["note"] = f"http {r.status_code}"
                continue
            data = r.content[:15 * 1024 * 1024]
            if len(data) < 4000:
                row["note"] = "too small file"
                continue
            im = Image.open(io.BytesIO(data))
            im.load()
            if im.width < 300 or im.height < 250 or im.width * im.height < 150000:
                row["note"] = f"too small {im.width}x{im.height}"
                continue
            if not (0.35 <= im.width / im.height <= 3.0):
                row["note"] = f"odd shape {im.width}x{im.height}"
                continue
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.size) > 1024:
                im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            dest = folder / f"{row['candidate_id']}_{row['engine']}.jpg"
            folder.mkdir(parents=True, exist_ok=True)
            im.save(dest, "JPEG", quality=92, optimize=True)
            row["file"] = str(dest.relative_to(ROOT)).replace("\\", "/")
            row["width"], row["height"] = im.size
            row["bytes"] = dest.stat().st_size
            row["status"] = "downloaded"
            row["note"] = ""
            return row
        except Exception as e:
            row["note"] = type(e).__name__ + ": " + str(e)[:80]
    row["status"] = row.get("status") or "failed_dl"
    row["status"] = "failed_dl" if row["status"] == "new" else row["status"]
    return row


def save(rows):
    pd.DataFrame(rows, columns=COLS).to_csv(MANIFEST, index=False, encoding="utf-8", lineterminator="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["low", "mid", "rest", "all"], default="low")
    ap.add_argument("--places", help="comma separated place_ids")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--engine", choices=["bing", "baidu", "official"])
    args = ap.parse_args()

    places, counts = load_inputs()
    wanted = set(args.places.split(",")) if args.places else None
    plan = build_plan(places, counts, args.group, wanted)
    if args.engine:
        plan = [x for x in plan if x["engine"] == args.engine]
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        stored = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False).fillna("")
        for c in COLS:
            if c not in stored.columns:
                stored[c] = ""
        stored = stored[COLS]
        done_ids = set(stored["candidate_id"])
    else:
        stored = pd.DataFrame(columns=COLS)
        done_ids = set()
    downloaded_by = stored[stored["status"] == "downloaded"].groupby(["place_id", "engine"]).size().to_dict()
    print(f"{len(plan)} queries; {len(stored)} rows listed", flush=True)

    session = make_session()
    for i, step in enumerate(plan, 1):
        pid, engine, query = step["place_id"], step["engine"], step["query"]
        if engine == "bing":
            found = bing_search(session, query)
        elif engine == "baidu":
            found = baidu_search(session, query)
        else:
            found = official_search(session, query)
        per_query = 40 if engine == "official" else MAX_PER_QUERY
        per_place = 45 if engine == "official" else MAX_PER_PLACE_ENGINE
        already = downloaded_by.get((pid, engine), 0)
        rows = []
        for item in found:
            target_pid = pid
            if engine == "official":
                if pid == "hall_7" and "nanyang-crescent" in item["image_url"].lower():
                    continue
                cm = re.search(r"hall-(\d+)-canteen", item["image_url"].lower())
                if cm and pid == f"hall_{cm.group(1)}" and f"canteen_{cm.group(1)}" in places:
                    target_pid = f"canteen_{cm.group(1)}"
            cid = candidate_id(engine, item["image_url"])
            if cid in done_ids:
                continue
            ok = True if engine == "official" else relevant(pid, engine, item["title"], item["page_url"], places)
            rows.append({
                "candidate_id": cid, "place_id": target_pid, "query": query, "engine": engine,
                "title": item["title"][:300], "page_url": item["page_url"][:500],
                "image_url": item["image_url"][:700], "thumb_url": item["thumb_url"][:700],
                "file": "", "width": "", "height": "", "bytes": "",
                "status": "new" if ok else "title_mismatch",
                "note": "" if ok else "title/url has no place or NTU term",
            })
            if sum(1 for r in rows if r["status"] == "new") >= min(per_query, max(0, per_place - already)):
                break
        n_ok = sum(1 for r in rows if r["status"] == "new")
        print(f"[{i}/{len(plan)}] {pid} | {engine} | {query} -> {len(found)} hits, {len(rows)} new, {n_ok} to download", flush=True)
        if n_ok and not args.skip_download:
            jobs = [(r, r["page_url"], RAW / pid) for r in rows if r["status"] == "new"]
            with ThreadPoolExecutor(max_workers=8) as ex:
                done_rows = list(ex.map(fetch_one, jobs))
            by_id = {r["candidate_id"]: r for r in done_rows}
            rows = [by_id.get(r["candidate_id"], r) for r in rows]
            downloaded_by[(pid, engine)] = already + sum(1 for r in rows if r["status"] == "downloaded")
        stored = pd.concat([stored, pd.DataFrame(rows, columns=COLS)], ignore_index=True)
        done_ids.update(r["candidate_id"] for r in rows)
        save(stored)
        time.sleep(0.6)
    print("done;", len(stored), "rows in", MANIFEST)


if __name__ == "__main__":
    main()
