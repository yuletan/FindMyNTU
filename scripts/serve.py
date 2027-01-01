"""Web page: give it a photo, see which NTU place it is.

  python -X utf8 scripts/serve.py [port]            only this computer: open http://127.0.0.1:8000
  python -X utf8 scripts/serve.py --share [port]    also a temporary public link through Cloudflare (default port 8001)

Photos are matched, and the text in them is read, in memory; nothing is saved. In shared mode the page needs a password (new on every start), and
the NTU photos are never sent, because they belong to their uploaders. Ctrl+C turns the link off.
"""
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(100_000_000))  # refuse images that unpack to a huge size

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT, load_config, load_places, load_shops  # noqa: E402
from pipeline.collage import panels  # noqa: E402
from pipeline.details import Details, detail_cfg, squares  # noqa: E402
from pipeline.matching import CONFIDENT, Matcher, describe, load_model, pixels_for_model, verdict  # noqa: E402
from pipeline.text_evidence import Reader, combine  # noqa: E402

MAX_BYTES = 30 * 1024 * 1024
PAGE = ROOT / "web" / "index.html"
LOGIN = ROOT / "web" / "login.html"
LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"  # none that look alike


class Share:
    """Password and address of a shared page. The address is known only once the tunnel is up."""

    def __init__(self):
        self.password = "-".join("".join(secrets.choice(LETTERS) for _ in range(5)) for _ in range(2))
        self.token = secrets.token_urlsafe(32)
        self.host = None


def look(images, model):
    """Photos -> (vectors, vectors of the squares, usefulness of the squares)."""
    import torch
    parts = [squares(model, torch.from_numpy(np.stack([pixels_for_model(im) for im in images[i:i + 4]]))) for i in range(0, len(images), 4)]
    return tuple(np.concatenate(x) for x in zip(*parts))


def answer(matcher, model, lock, cfg, data, with_photos=True, reader=None, details=None):
    """Bytes of an uploaded image -> the JSON the page shows. Raises ValueError if it is not a readable image.

    Without a reader (OCR) the answer comes from the photo alone. With details (v2.1), a photo match that is not
    confident gets a second look at small details. "score" is always the photo match.
    """
    try:
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error:
        im = None
    if im is None:
        raise ValueError("This file can't be read as an image. Use JPEG, PNG or WebP. iPhone HEIC photos need converting first.")
    places = matcher.places
    reading = reader.start(im) if reader else None
    boxes = panels(im) if details else []
    h, w = im.shape[:2]
    views = [(0, 0, w, h), *boxes]
    with lock:
        if details:
            vecs, tokens, useful = look([im[y0:y1, x0:x1] for x0, y0, x1, y1 in views], model)
        else:
            vecs = describe(model, [im])
    photos = max(3, cfg["detail_photos"]) if details else 3
    tops = [matcher.top(v, places=len(places), photos=photos) for v in vecs]
    bar = cfg["collage_min"] if boxes else None
    if details and not boxes and tops[0][0][1] < cfg["not_ntu_below"]:      # perhaps only a part shows NTU, e.g. a small picture on top
        views += [(c * w // 3, r * h // 3, (c + 1) * w // 3, (r + 1) * h // 3) for r in range(3) for c in range(3)] if min(h, w) >= 3 else []
        with lock:
            more = look([im[y0:y1, x0:x1] for x0, y0, x1, y1 in views[1:]], model) if len(views) > 1 else ()
        if more:
            vecs, tokens, useful = (np.concatenate(x) for x in zip((vecs, tokens, useful), more))
            tops += [matcher.top(v, places=len(places), photos=photos) for v in vecs[1:]]
        bar = cfg["part_min"]
    # A collage is answered from its best NTU picture. The other NTU places in it are listed.
    chosen, seen = 0, {}
    good = [i for i in range(1, len(tops)) if tops[i][0][1] >= bar]
    whole = [s for _, s, _ in tops[0]]
    if good and not (verdict(whole, cfg) == CONFIDENT and whole[0] >= max(tops[i][0][1] for i in good)):
        good.sort(key=lambda i: -tops[i][0][1])
        chosen = good[0]
        for i in good:
            seen.setdefault(tops[i][0][0], tops[i][0][1])
    found = tops[chosen]
    items = reading.result() if reading else []
    if chosen:                                         # text in another picture says nothing about this one
        x0, y0, x1, y1 = views[chosen]
        items = [t for t in items if x0 <= (t[2] + t[4]) / 2 * w <= x1 and y0 <= (t[3] + t[5]) / 2 * h <= y1]
    lines, strong, weak = reader.rules.read(items, cfg["text_min_score"]) if reading else ([], set(), set())
    score, used = {p: s for p, s, _ in found}, cfg
    second_look = bool(details) and verdict([s for _, s, _ in found], cfg) != CONFIDENT
    if second_look:
        score, used = details.scores(tokens[chosen], useful[chosen], found, cfg, also=strong), detail_cfg(cfg)
    if reading:
        result, order = combine(score, strong, weak, places, used)
    else:
        order = sorted(score, key=lambda p: -score[p])
        result = verdict([score[p] for p in order], used)
    hits_of = {p: hits[:3] for p, _, hits in found}
    top = [(p, hits_of[p][0][1] if p in hits_of else 0.0, hits_of.get(p, [])) for p in order[:3]]
    text = [{**x, "places": [places[p]["name"] for p in x["places"]]} for x in lines]
    others = [p for p in seen if boxes and p not in (tops[chosen][0][0], order[0])] if chosen else []
    collage = {"pictures": len(boxes), "others": [{"name": places[p]["name"], "score": round(seen[p], 3)} for p in others]} if chosen else None
    return {
        "verdict": result,
        "text": text,
        "second_look": second_look,
        "collage": collage,
        "thresholds": cfg,
        "places": [{
            "name": places[p]["name"],
            "parent": places[places[p]["parent"]]["name"] if places[p]["parent"] else None,
            "score": round(score, 3),
            "photos": [{"url": f"/ref/{i}", "score": round(s, 3), "zone": matcher.ref["zone"][i].replace("_", " ")} for i, s in hits] if with_photos else [],
        } for p, score, hits in top],
    }


def handler(matcher, model, cfg, share=None, reader=None, details=None):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        timeout = 60

        def send(self, code, body, kind, headers=()):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def fail(self, code, text):
            self.close_connection = True
            self.send(code, json.dumps({"error": text}).encode(), "application/json")

        def allowed(self):
            """Refuse other websites that try to reach this page through the browser."""
            port = self.server.server_address[1]
            origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
            if share and share.host:
                origins.add(f"https://{share.host}")
            return (self.headers.get("Host") in {o.split("//")[1] for o in origins}
                    and self.headers.get("Origin") in {None, *origins})

        def signed_in(self):
            if not share:
                return True
            try:
                cookie = SimpleCookie(self.headers.get("Cookie", "")).get("findmyntu")
            except CookieError:
                return False
            return cookie is not None and hmac.compare_digest(cookie.value.encode(), share.token.encode())

        def size(self):
            text = self.headers.get("Content-Length", "")
            return int(text) if text.isascii() and text.isdigit() else None

        def login_page(self, code, error=""):
            self.send(code, LOGIN.read_bytes().replace(b"<!--error-->", error.encode()), "text/html; charset=utf-8")

        def login(self):
            size = self.size()
            if size is None or size > 1000:
                return self.fail(400, "Bad request.")
            given = parse_qs(self.rfile.read(size).decode("utf-8", "replace")).get("password", [""])[0].strip().lower()
            if not hmac.compare_digest(given.encode(), share.password.encode()):
                time.sleep(1)
                return self.login_page(401, '<p role="alert">Wrong password. Try again.</p>')
            self.send(303, b"", "text/plain", [("Location", "/"), (
                "Set-Cookie", f"findmyntu={share.token}; Path=/; HttpOnly; Secure; SameSite=Lax")])

        def do_GET(self):
            if not self.allowed():
                return self.fail(403, "This address is not allowed.")
            if self.path.split("?")[0] == "/":
                if not self.signed_in():
                    return self.login_page(200)
                page = PAGE.read_bytes()
                if share:
                    page = page.replace(b'data-mode="local"', b'data-mode="shared"')
                return self.send(200, page, "text/html; charset=utf-8")
            number = self.path.removeprefix("/ref/")
            if (not share and self.path.startswith("/ref/") and number.isascii() and number.isdigit()
                    and int(number) < len(matcher.ref)):
                return self.send(200, (ROOT / matcher.ref["image_path"][int(number)]).read_bytes(), "image/jpeg")
            self.fail(404, "Not found.")

        def do_POST(self):
            if not self.allowed():
                return self.fail(403, "This address is not allowed.")
            if share and self.path == "/login":
                return self.login()
            if not self.signed_in():
                return self.fail(401, "Reload the page and enter the password.")
            if self.path != "/api/match":
                return self.fail(404, "Not found.")
            size = self.size()
            if size is None:
                return self.fail(411, "The upload has no size.")
            if size > MAX_BYTES:
                return self.fail(413, "This image is over 30 MB. Use a smaller one.")
            try:
                out = answer(matcher, model, lock, cfg, self.rfile.read(size), with_photos=not share, reader=reader, details=details)
            except ValueError as e:
                return self.fail(400, str(e))
            self.send(200, json.dumps(out).encode(), "application/json")

        def log_message(self, *args):
            pass

    return Handler


def open_tunnel(port, share):
    """Start a Cloudflare quick tunnel and wait for its address."""
    tunnel = subprocess.Popen(["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    connected = threading.Event()

    def read():  # keeps reading, or cloudflared would block on a full pipe
        for line in tunnel.stderr:
            if m := re.search(r"https://([a-z0-9-]+\.trycloudflare\.com)", line):
                share.host = share.host or m[1]
            if "Registered tunnel connection" in line:
                connected.set()
    threading.Thread(target=read, daemon=True).start()
    if not connected.wait(60) or not share.host:
        tunnel.terminate()
        raise SystemExit("Cloudflare did not give an address. Check the internet connection and try again.")
    return tunnel


def main():
    args = sys.argv[1:]
    share = Share() if "--share" in args else None
    ports = [a for a in args if a != "--share"]
    port = int(ports[0]) if ports else 8001 if share else 8000
    print("Loading the model and the labelled images...", flush=True)
    reader = Reader(load_places(), load_shops())
    reader.start(np.zeros((64, 64, 3), np.uint8)).result()     # load it now, not on the first photo
    matcher, cfg = Matcher(), load_config()["matching"]
    details = Details(matcher.ref["image_path"]) if cfg["version"] == "v2.1" else None
    server = ThreadingHTTPServer(("127.0.0.1", port), handler(matcher, load_model(), cfg, share, reader, details))
    tunnel = open_tunnel(port, share) if share else None
    if share:
        print(f"Link:     https://{share.host}\nPassword: {share.password}", flush=True)
    else:
        print(f"Ready: http://127.0.0.1:{port}", flush=True)
    print("Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if tunnel:
            tunnel.terminate()


if __name__ == "__main__":
    main()
