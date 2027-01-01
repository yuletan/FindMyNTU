"""Decide what the text in a photo says about the place, and add that to the photo match.

Strong: a room code or a building name. Weak: a shop name, a lecture theatre number or a three-letter short name, because
these exist in more than one building. Ignored: direction signs, and signs that name several unrelated places.
"""
from concurrent.futures import ThreadPoolExecutor
import re

from . import ocr
from .matching import CONFIDENT, NOT_NTU, NOT_SURE, verdict
from .signs import find_room_codes, place_for_code

STRONG, WEAK, DIRECTION, PLAIN = "strong", "weak", "direction", ""

_LIFT = re.compile(r"^\W*(?:↑\s*↓|↓\s*↑)\W*$")            # lift buttons, not a direction
_ARROW = re.compile(r"[←-⇿➔-➾►▶◀◄]|<-|->")
_POINTS = re.compile(r"\b(?:to|towards?|way to|next to|near|nearest|opposite|behind|start|end|exit)\b[\s:]*$", re.I)


def _pattern(name):
    """The whole name, exact words, but with any spacing or punctuation: OCR drops spaces ("CRESCENTHALL").
    "Lecture Hall 3" is not Hall 3."""
    words = re.findall(r"\w+", name)
    return re.compile(r"(?<![A-Za-z0-9])(?<!lecture )(?<!lecture)" + r"[\W_]*".join(map(re.escape, words)) + r"(?![A-Za-z0-9])", re.I)


class TextRules:
    def __init__(self, places, shops):
        """shops: {zone: [spellings on signs]} from places.yaml."""
        self.places = places
        self.names, self.short = [], {}
        for pid, p in places.items():
            for name in {re.sub(r"\s*\(.*\)", "", p["name"]), *p["aliases"]}:
                if re.fullmatch(r"[A-Z]{1,3}", name):
                    self.short.setdefault(name, set()).add(pid)
                else:
                    self.names.append((_pattern(name), pid))
        self.shops = []
        for zone, spellings in shops.items():
            owners = {pid for pid, p in places.items() if zone in p.get("zones", [])}
            self.shops += [(_pattern(s), owners) for s in spellings]
        self.theatres = {}
        for pid, p in places.items():
            for zone in p.get("zones", []):
                if re.fullmatch(r"lt\d+[a-z]?", zone):
                    self.theatres.setdefault(zone.upper(), set()).add(pid)

    def supports(self, pid, match=""):
        """The place itself, the places inside it, and places named after it ("Hall 2" -> Hall 2 bus stop)."""
        out = {pid} | {k for k, p in self.places.items() if p["parent"] == pid}
        if match:
            rx = _pattern(match)
            out |= {k for k, p in self.places.items() if any(rx.match(n) for n in [p["name"], *p["aliases"]])}
        return out

    def _find(self, text):
        """[(start, end, strength, place ids it names, place ids it supports)]"""
        found = []
        for rx, pid in self.names:
            found += [(m.start(), m.end(), STRONG, {pid}, self.supports(pid, m[0])) for m in rx.finditer(text)]
        # "Graduate Hall 1" also contains "Hall 1": keep the longest
        found = [f for f in found if not any(g[0] <= f[0] and f[1] <= g[1] and g[1] - g[0] > f[1] - f[0] for g in found)]
        for code in find_room_codes(text):
            at = re.search(r"\s?".join(map(re.escape, code)), text, re.I)
            a, b = at.span() if at else (0, len(text))
            pid = place_for_code(code, self.places)
            if pid:
                found.append((a, b, STRONG, {pid}, self.supports(pid)))
            elif code in self.theatres:
                found.append((a, b, WEAK, self.theatres[code], self.theatres[code]))
        for rx, owners in self.shops:
            found += [(m.start(), m.end(), WEAK, owners, owners) for m in rx.finditer(text)]
        return found

    def read(self, items, min_score):
        """OCR items -> (one {text, kind, places} per line read with enough certainty, strong place ids, weak place ids)."""
        lines = [dict(text=t, kind=PLAIN, places=[]) for t, *_ in items]
        arrows = [i for i, x in enumerate(items) if _ARROW.search(x[0]) and not _LIFT.match(x[0])]
        hits = []
        for sign in _signs(items, min_score):
            text, spans = "", []
            for i in sign:
                spans.append((len(text), len(text) + len(items[i][0]), i))
                text += items[i][0] + "\n"
            for a, b, strength, named, supports in self._find(text):
                on = [i for s, e, i in spans if s < b and a < e]
                points = (any(_beside(items[i], items[j]) for i in on for j in arrows)
                          or _POINTS.search(text[:a]) is not None)
                hits.append((on, DIRECTION if points else strength, named, supports))
        for i, x in enumerate(items):
            if x[1] >= min_score and x[0].strip() in self.short:
                named = self.short[x[0].strip()]
                points = any(_beside(x, items[j]) for j in arrows)
                hits.append(([i], DIRECTION if points else WEAK, named, set().union(*(self.supports(p) for p in named))))
        strong = [h for h in hits if h[1] == STRONG]
        common = set.intersection(*(h[3] for h in strong)) if strong else set()
        if strong and not common:                      # several unrelated places: a directory or direction sign
            hits = [(on, DIRECTION if k == STRONG else k, n, s) for on, k, n, s in hits]
        rank = [PLAIN, DIRECTION, WEAK, STRONG]
        for on, kind, named, _ in hits:
            for i in on:
                if rank.index(kind) > rank.index(lines[i]["kind"]):
                    lines[i].update(kind=kind, places=sorted(named))
        weak = set().union(*(h[3] for h in hits if h[1] == WEAK))
        return [x for x, item in zip(lines, items) if item[1] >= min_score], common, weak


class Reader:
    """Reads one photo at a time in its own thread, so it runs while the photo is being matched."""

    def __init__(self, places, shops):
        self.rules, self.pool = TextRules(places, shops), ThreadPoolExecutor(1)

    def start(self, im):
        return self.pool.submit(ocr.read_image, im)


def _beside(a, b):
    """Same line of a sign: heights overlap, and the gap is small. Boxes are shares of the photo."""
    if a is b:
        return True
    h = max(a[5] - a[3], b[5] - b[3])
    return abs((a[3] + a[5]) - (b[3] + b[5])) / 2 < h * .7 and max(a[2], b[2]) - min(a[4], b[4]) < 3 * h


def _signs(items, min_score):
    """Group lines that sit directly under each other, so a name split over lines is still found."""
    left = sorted((i for i, x in enumerate(items) if x[1] >= min_score), key=lambda i: items[i][3])
    while left:
        sign = [left.pop(0)]
        for i in list(left):
            a, b = items[sign[-1]], items[i]
            h = min(a[5] - a[3], b[5] - b[3])
            if -h * .5 < b[3] - a[5] < h and min(a[4], b[4]) - max(a[2], b[2]) > 0:
                sign.append(i)
                left.remove(i)
        yield sign


def combine(photo, strong, weak, places, cfg):
    """photo: {place: best similarity}. Returns (verdict, places in order).

    Text moves places up. An answer is confident only if photo and text agree on the first place, and only strong text
    can overrule "probably not in NTU" (to "not sure").
    """
    best = max(photo, key=photo.get)
    if any(places[p]["parent"] == best for p in strong):   # a sign of a place inside this building fits the building too
        strong = strong | {best}
    if not strong & set(photo):                        # a place we have no photos of
        photo = photo | {p: 0.0 for p in strong}
    sure = {p: s + cfg["text_strong"] * (p in strong) for p, s in photo.items()}
    order = sorted(photo, key=lambda p: -(sure[p] + cfg["text_weak"] * (p in weak)))
    if max(photo.values()) < cfg["not_ntu_below"]:
        return (NOT_SURE if strong else NOT_NTU), order
    first = order[0]
    v = verdict([sure[first], *sorted((sure[p] for p in order[1:]), reverse=True)], cfg)
    if v == NOT_NTU or v == CONFIDENT and (first != best or strong and first not in strong):
        v = NOT_SURE
    return v, order
