"""Contact sheets for review. They stay local (data/ is git-ignored)."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def contact_sheet(items, out, cols=5, cell=(384, 216)):
    """items: [(image path, caption), ...]"""
    w, h, bar = *cell, 18
    sheet = Image.new("RGB", (cols * w, -(-len(items) // cols) * (h + bar)), "black")
    draw = ImageDraw.Draw(sheet)
    for i, (path, text) in enumerate(items):
        x, y = i % cols * w, i // cols * (h + bar)
        with Image.open(path) as im:
            thumb = ImageOps.contain(im.convert("RGB"), cell)
        sheet.paste(thumb, (x + (w - thumb.width) // 2, y + bar))
        draw.text((x + 4, y + 2), text, fill="yellow", font_size=13)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)
