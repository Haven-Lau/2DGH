"""Stack the before/after beta-line renders into one comparison sheet per view."""

import os
from PIL import Image, ImageDraw, ImageFont

BEFORE = "output/beta_line/before"
AFTER = "output/beta_line/after"
OUT = "output/beta_line/compare"
VIEWS = ["face_on", "elev30", "elev60", "az35"]


def font(size):
    for name in ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "LiberationSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except IOError:
            pass
    return ImageFont.load_default()


os.makedirs(OUT, exist_ok=True)
for v in VIEWS:
    a = Image.open(os.path.join(BEFORE, f"{v}.png")).convert("RGB")
    b = Image.open(os.path.join(AFTER, f"{v}.png")).convert("RGB")
    gap = 6
    sheet = Image.new("RGB", (a.width, a.height + gap + b.height), (40, 40, 40))
    sheet.paste(a, (0, 0))
    sheet.paste(b, (0, a.height + gap))
    ImageDraw.Draw(sheet).line([(0, a.height + gap // 2), (a.width, a.height + gap // 2)],
                               fill=(255, 90, 90), width=gap)
    path = os.path.join(OUT, f"{v}.png")
    sheet.save(path)
    print(path)

# One tall sheet with every view.
sheets = [Image.open(os.path.join(OUT, f"{v}.png")) for v in VIEWS]
w = sheets[0].width
total = sum(s.height for s in sheets) + 20 * (len(sheets) - 1)
allv = Image.new("RGB", (w, total), (0, 0, 0))
y = 0
for s in sheets:
    allv.paste(s, (0, y))
    y += s.height + 20
allv.save(os.path.join(OUT, "all_views.png"))
print(os.path.join(OUT, "all_views.png"))
