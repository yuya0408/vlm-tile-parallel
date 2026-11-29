"""results/ の記録から集計の表を作り、results/summary.md に書く（APIは呼ばない）。

使い方:
  python summarize.py
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from measure import Boats

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"

# 単価（USD / 100万トークン、gemini-3.8-flash、有料枠Standard、2026-12-31まで）
PRICE_IN = 0.75
PRICE_OUT = 3.75

LABELS = {
    ("1", "sequential", "schema"): "分割なし",
    ("2", "sequential", "schema"): "2x2・逐次",
    ("2", "parallel", "schema"): "2x2・並列",
    ("3", "sequential", "schema"): "3x3・逐次",
    ("3", "parallel", "schema"): "3x3・並列",
    ("2", "parallel", "json"): "2x2・並列・JSONモード",
}


def classify(text: str) -> str:
    """出力を「正しい形」「JSONとして壊れた」「JSONだが形が違う」に分ける。"""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return "invalid_json"
    try:
        Boats.model_validate(obj)
        return "ok"
    except ValidationError:
        return "wrong_shape"


def fmt(xs: list[float]) -> str:
    return " / ".join(f"{x:.1f}" for x in xs)


def main() -> None:
    runs = list(csv.DictReader((RESULTS / "runs.csv").open(encoding="utf-8")))
    tiles = list(csv.DictReader((RESULTS / "tiles.csv").open(encoding="utf-8")))

    by_cond: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        by_cond[(r["grid"], r["mode"], r["output"])].append(r)

    out = ["# 集計", "", f"記録: {len(runs)}本、呼び出し{len(tiles)}回。秒は3回の値と平均。", ""]

    # 待ち時間
    out += [
        "## 待ち時間（スキーマ固定）",
        "",
        "| 条件 | 総時間 | 平均 | タイルの合計（平均） | 一番遅い1枚（平均） | 枠の数 | 出力トークン（平均） | 429 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, label in LABELS.items():
        if key[2] != "schema":
            continue
        rs = by_cond[key]
        tot = [float(r["total_s"]) for r in rs]
        boxes = [int(r["n_boxes"]) for r in rs if r["n_boxes"]]
        out.append(
            f"| {label} | {fmt(tot)} | {st.mean(tot):.1f} "
            f"| {st.mean(float(r['sum_tile_latency_s']) for r in rs):.1f} "
            f"| {st.mean(float(r['max_tile_latency_s']) for r in rs):.1f} "
            f"| {min(boxes)}〜{max(boxes)} "
            f"| {st.mean(int(r['output_tokens']) for r in rs):,.0f} "
            f"| {sum(int(r['n_429']) for r in rs)} |"
        )
    base = st.mean(float(r["total_s"]) for r in by_cond[("1", "sequential", "schema")])
    out += [""]
    for g in ("2", "3"):
        seq = st.mean(float(r["total_s"]) for r in by_cond[(g, "sequential", "schema")])
        par = st.mean(float(r["total_s"]) for r in by_cond[(g, "parallel", "schema")])
        out.append(f"- {g}x{g}: 逐次÷並列 = {seq / par:.1f}倍、分割なし÷並列 = {base / par:.1f}倍")
    out.append("")

    # タイルごと（スキーマ固定の分割あり）: 待ち時間は船の数（出力の長さ）で決まる
    out += ["## タイルごとの平均（スキーマ固定）", "", "| 分割 | タイル | 待ち時間 | 枠の数 | 出力トークン |", "|---|---|---|---|---|"]
    per_tile: dict[tuple, list[dict]] = defaultdict(list)
    for t in tiles:
        if t["output"] == "schema" and t["grid"] in ("2", "3"):
            per_tile[(t["grid"], int(t["tile"]))].append(t)
    for (g, i), ts in sorted(per_tile.items()):
        out.append(
            f"| {g}x{g} | {i} | {st.mean(float(t['last_attempt_s']) for t in ts):.1f} "
            f"| {st.mean(int(t['n_boxes']) for t in ts):.0f} | {st.mean(int(t['output_tokens']) for t in ts):,.0f} |"
        )
    out.append("")

    # 構造化出力
    out += ["## 構造化出力（2x2・並列）", "", "| 出力形式 | 呼び出し | 正しい形 | JSONとして壊れた | JSONだが形が違う |", "|---|---|---|---|---|"]
    for output, label in (("schema", "スキーマ固定"), ("json", "JSONモード")):
        counts: dict[str, int] = defaultdict(int)
        for r in by_cond[("2", "parallel", output)]:
            for f in sorted((RAW / r["run_id"]).glob("tile*.json")):
                text = json.loads(f.read_text(encoding="utf-8"))["response"]["text"]
                counts[classify(text)] += 1
        n = sum(counts.values())
        out.append(f"| {label} | {n} | {counts['ok']} | {counts['invalid_json']} | {counts['wrong_shape']} |")
    out.append("")

    # 費用とキャッシュ
    pin = sum(int(r["prompt_tokens"]) for r in runs)
    pout = sum(int(r["output_tokens"]) for r in runs)
    cached = [t["cached_tokens"] for t in tiles if t["cached_tokens"] not in ("", "0")]
    out += [
        "## 費用とキャッシュ",
        "",
        f"- 入力 {pin:,} トークン、出力 {pout:,} トークン → ${pin * PRICE_IN / 1e6 + pout * PRICE_OUT / 1e6:.2f}"
        f"（単価 入力${PRICE_IN}・出力${PRICE_OUT} / 100万トークン）",
        f"- キャッシュ済みトークンが記録された呼び出し: {len(cached)}回",
        "",
    ]

    (RESULTS / "summary.md").write_bytes("\n".join(out).encode("utf-8"))
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
