"""記事の図を作る。

使い方:
  python figures.py                       # figures/ に4枚を出す
  python figures.py --font <日本語フォント>  # Windows以外では日本語フォントのパスを渡す

results/raw のうち、3x3の逐次・並列で総時間が中央の回（下の SEQ・PAR）を使う。
"""
import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

repo = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=repo / "figures")
ap.add_argument("--font", default="C:/Windows/Fonts/YuGothB.ttc", help="日本語フォント（既定は游ゴシック Bold）")
args = ap.parse_args()

font_manager.fontManager.addfont(args.font)
matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=args.font).get_name()

out = args.out
out.mkdir(parents=True, exist_ok=True)
RAW = repo / "results" / "raw"
PAR = "20261129-191551_main_07_g3_parallel_schema_r2"
SEQ = "20261129-191551_main_12_g3_sequential_schema_r2"
W_OUT = 1600

img = Image.open(repo / "data" / "marina.jpg").convert("RGB")
W, H = img.size
scale = W_OUT / W
small = img.resize((W_OUT, round(H * scale)), Image.LANCZOS)
small.save(out / "fig1_marina.jpg", quality=85)
font = ImageFont.truetype(args.font, 40)
font_l = ImageFont.truetype(args.font, 64)


def edges(grid, n):
    return [round(n * i / grid) for i in range(grid + 1)]


def draw_grid(im, grid, width=6):
    d = ImageDraw.Draw(im)
    w, h = im.size
    for x in edges(grid, w)[1:-1]:
        d.line([(x, 0), (x, h)], fill=(255, 220, 0), width=width)
    for y in edges(grid, h)[1:-1]:
        d.line([(0, y), (w, y)], fill=(255, 220, 0), width=width)
    return d


# 図2: 分割線（2x2・3x3 を横に並べる）
half = small.resize((W_OUT // 2, round(H * scale / 2)), Image.LANCZOS)
pair = Image.new("RGB", (W_OUT + 20, half.height), "white")
for i, g in enumerate([2, 3]):
    t = half.copy()
    d = draw_grid(t, g, width=4)
    d.text((14, 8), f"{g}x{g}", fill=(255, 220, 0), font=font, stroke_width=3, stroke_fill="black")
    pair.paste(t, (i * (half.width + 20), 0))
pair.save(out / "fig2_grid.jpg", quality=85)

# 図3: 3x3 に検出した枠を重ねる（並列・中央値の回）
boxed = small.copy()
d = draw_grid(boxed, 3)
xs, ys = edges(3, W), edges(3, H)
labels = []
for k in range(9):
    rec = json.loads((RAW / PAR / f"tile{k}.json").read_text(encoding="utf-8"))
    r, c = divmod(k, 3)
    x0, y0, tw, th = xs[c], ys[r], xs[c + 1] - xs[c], ys[r + 1] - ys[r]
    boats = json.loads(rec["response"]["text"])["boats"]
    for b in boats:
        ymin, xmin, ymax, xmax = b["box_2d"]
        box = [(x0 + xmin / 1000 * tw) * scale, (y0 + ymin / 1000 * th) * scale,
               (x0 + xmax / 1000 * tw) * scale, (y0 + ymax / 1000 * th) * scale]
        d.rectangle(box, outline=(255, 40, 40), width=2)
    res = rec["result"]
    labels.append((k, len(boats), res["latency_s"], res["output_tokens"]))
    # 記事の幅（約700px）に縮めても読めるよう、大きめの文字を黒い下地に置く
    pos = (x0 * scale + 8, y0 * scale + 8)
    text = f"{len(boats)}個 {res['latency_s']:.1f}秒"
    l, t, r_, b_ = d.textbbox(pos, text, font=font_l)
    d.rectangle((l - 8, t - 8, r_ + 8, b_ + 8), fill="black")
    d.text(pos, text, fill="white", font=font_l)
boxed.save(out / "fig3_boxes.jpg", quality=85)
print("tile, boxes, latency, out_tokens")
for row in labels:
    print(row)

# 図4: 逐次と並列の時間軸（3x3・中央値の回）
fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
for ax, run, title in [(axes[0], SEQ, "逐次（前の応答を待ってから次を送る）"),
                       (axes[1], PAR, "並列（9枚を一度に送る）")]:
    recs = [json.loads((RAW / run / f"tile{k}.json").read_text(encoding="utf-8"))["result"] for k in range(9)]
    total = max(x["end_s"] for x in recs)
    slowest = max(recs, key=lambda x: x["latency_s"])["tile"]
    for x in recs:
        color = "#d9480f" if x["tile"] == slowest and run == PAR else "#4263eb"
        ax.barh(x["tile"], x["end_s"] - x["start_s"], left=x["start_s"], color=color, height=0.7)
    ax.axvline(total, color="black", lw=1, ls="--")
    ax.text(total + 0.8, 4, f"総時間 {total:.1f}秒", va="center", fontsize=11)
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_yticks(range(9))
    ax.set_yticklabels([f"タイル{k}" for k in range(9)], fontsize=8)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    print(run, "total", round(total, 1), "slowest tile", slowest)
axes[1].set_xlabel("1枚目を送ってからの経過時間（秒）")
axes[1].set_xlim(0, 95)
fig.tight_layout()
fig.savefig(out / "fig4_timeline.png", dpi=150)
