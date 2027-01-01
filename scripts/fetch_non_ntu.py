"""Get photos that are not NTU, to test the cutoff: part of the MIT Places365 validation set (research use, keep local).

  python -X utf8 scripts/fetch_non_ntu.py

Reads the archives as a stream and stops once it has enough, so only part of the 2.3 GB archive is read and little is stored.
  data/non_ntu/choose/  1,000 photos used to choose the thresholds
  data/non_ntu/test/    the next 1,000, used only to test them
  data/non_ntu/own/     put your own non-NTU photos here; check_cutoff.py reports them separately

In choose and test, half are look-alikes: scenes that also exist on a campus (corridor, food court, dorm, library).
"""
from pathlib import Path
import sys
import tarfile
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT  # noqa: E402

OUT = ROOT / "data" / "non_ntu"
BASE = "http://data.csail.mit.edu/places/places365/"
NAMES = "https://raw.githubusercontent.com/CSAILVision/places365/master/categories_places365.txt"
PER_SET = 500
LOOKALIKE = set("""campus corridor dorm_room food_court cafeteria dining_hall lecture_room classroom library/indoor
library/outdoor auditorium atrium/public lobby entrance_hall elevator_lobby mezzanine staircase courtyard plaza promenade
office_building building_facade apartment_building/outdoor youth_hostel bus_station/indoor restaurant coffee_shop
fastfood_restaurant bookstore supermarket gymnasium/indoor swimming_pool/outdoor athletic_field/outdoor soccer_field
basketball_court/indoor park botanical_garden japanese_garden formal_garden pond lawn patio roof_garden shopfront
computer_room conference_room conference_center physics_laboratory skyscraper crosswalk driveway street pavilion""".split())


def stream(name):
    return tarfile.open(fileobj=urllib.request.urlopen(BASE + name, timeout=120), mode="r|")


def labels():
    with urllib.request.urlopen(NAMES, timeout=60) as r:
        names = [line.split()[0][3:] for line in r.read().decode().splitlines()]
    with stream("filelist_places365-standard.tar") as tar:
        for m in tar:
            if m.name.endswith("places365_val.txt"):
                rows = (line.split() for line in tar.extractfile(m).read().decode().splitlines())
                return {f: names[int(i)] for f, i in rows}
    raise RuntimeError("places365_val.txt not found")


def main():
    (OUT / "own").mkdir(parents=True, exist_ok=True)
    kinds = labels()
    assert LOOKALIKE <= set(kinds.values()), LOOKALIKE - set(kinds.values())
    count = {"lookalike": 0, "other": 0}
    with stream("val_large.tar") as tar:
        for m in tar:
            name = Path(m.name).name
            kind = kinds.get(name)
            if kind is None or not m.isfile():
                continue
            s = "lookalike" if kind in LOOKALIKE else "other"
            if count[s] < 2 * PER_SET:
                folder = OUT / ("choose" if count[s] < PER_SET else "test") / s
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{kind.replace('/', '-')}__{name}").write_bytes(tar.extractfile(m).read())
                count[s] += 1
            if min(count.values()) == 2 * PER_SET:
                break
    print(count)


if __name__ == "__main__":
    main()
