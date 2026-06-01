"""Hình bằng chứng "sống": 2 ảnh táo thối NGOÀI dataset — phong cách SẠCH.
Chạy lại model thật (CPU) lấy dự đoán. Giải thích ở report.md (Hình 6);
ảnh chỉ giữ: ảnh + Dự đoán + Thực tế + ĐÚNG/SAI (không tiêu đề dài)."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="handover/model/best.pt")
ap.add_argument("--dir", default="handover/evidence/04_realworld_test")
a = ap.parse_args()
D = Path(a.dir).resolve()

CASES = [  # (file, nhãn ĐÚNG)
    ("test1_rotten_apple_studio.webp", "rottenapples"),
    ("test2_rotten_apple_blackrot.jpg", "rottenapples"),
]


def font(sz, bold=True):
    p = f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"
    return ImageFont.truetype(p, sz) if Path(p).exists() else ImageFont.load_default()


m = YOLO(a.model)
panels = []
for fn, truth in CASES:
    r = m(str(D / fn), device="cpu", imgsz=384, verbose=False)[0]
    pred = r.names[r.probs.top1]
    conf = float(r.probs.top1conf) * 100
    ok = pred == truth
    im = Image.open(D / fn).convert("RGB")
    im.thumbnail((360, 360))
    P = Image.new("RGB", (380, 360 + 132), "white")
    P.paste(im, ((380 - im.width) // 2, (360 - im.height) // 2))
    d = ImageDraw.Draw(P)
    y = 372
    d.text((14, y), f"Dự đoán:  {pred}  {conf:.1f}%", fill="black", font=font(20)); y += 30
    d.text((14, y), f"Thực tế:  {truth}", fill="black", font=font(20)); y += 34
    col = (0, 140, 0) if ok else (200, 0, 0)
    d.rectangle([10, y, 370, y + 36], outline=col, width=3)
    d.text((20, y + 5), "ĐÚNG" if ok else "SAI (tự tin nhưng sai)",
            fill=col, font=font(22))
    panels.append(P)

g = 22
W = sum(p.width for p in panels) + g * (len(panels) + 1)
H = panels[0].height + g * 2
fig = Image.new("RGB", (W, H), "white")
x = g
for p in panels:
    fig.paste(p, (x, g)); x += p.width + g
out = D / "realworld_test_result.png"
fig.save(out)
print("saved", out)
for fn, truth in CASES:
    r = m(str(D / fn), device="cpu", imgsz=384, verbose=False)[0]
    print(f"  {fn}: pred={r.names[r.probs.top1]} "
          f"{float(r.probs.top1conf)*100:.1f}% | truth={truth}")
