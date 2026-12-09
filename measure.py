"""高解像度の画像をタイルに分けてGeminiに送り、逐次と並列の待ち時間を測る。

使い方:
  python measure.py pilot           # タイル1枚だけ送り、出力の長さと時間を見る
  python measure.py main --reps 3   # 下の6条件を、各回の中で順をランダムにして流す

条件（並列はタイルをすべて同時に送る。上限は置かない）:
  分割なし / 2x2・逐次 / 2x2・並列 / 3x3・逐次 / 3x3・並列 （いずれもスキーマ固定）
  2x2・並列・JSONモード （構造化出力の比較用。2x2・並列・スキーマ固定と比べる）

記録:
  results/runs.csv   1本ごとの総時間・429の回数・トークン数の合計
  results/tiles.csv  タイルごとの開始・終了時刻、待ち時間、トークン数、枠の数
  results/raw/       生の応答（summarize.py・figures.py が読む）
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import os
import random
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from google import genai
from google.genai import errors, types
from PIL import Image
from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / "data" / "marina.jpg"
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"

MODEL = "gemini-3.8-flash"
THINKING = types.ThinkingLevel.LOW
JPEG_QUALITY = 90
MAX_ATTEMPTS = 6  # 429/503 のときの自前の再送を含む
RETRY_CODES = {429, 500, 503}

PROMPT = (
    "Detect every boat in this image. "
    "For each boat, return its bounding box as box_2d = [ymin, xmin, ymax, xmax], "
    "with coordinates normalized to 0-1000."
)
PROMPT_JSON_MODE = PROMPT + ' Respond with JSON of the form {"boats": [{"box_2d": [ymin, xmin, ymax, xmax]}, ...]}.'


class Boat(BaseModel):
    box_2d: list[int]


class Boats(BaseModel):
    boats: list[Boat]


# ---------- 準備 ----------


def load_api_key() -> str:
    if key := os.environ.get("GEMINI_API_KEY"):
        return key
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        k, _, v = line.partition("=")
        if k.strip() == "GEMINI_API_KEY":
            return v.strip().strip("'\"")
    raise SystemExit("GEMINI_API_KEY が見つからない")


def make_tiles(grid: int) -> list[bytes]:
    """画像を grid x grid に重なりなしで等分し、JPEGのバイト列にする（時間を測る前に1回だけ）。"""
    img = Image.open(IMAGE).convert("RGB")
    w, h = img.size
    xs = [round(w * i / grid) for i in range(grid + 1)]
    ys = [round(h * i / grid) for i in range(grid + 1)]
    tiles = []
    for r in range(grid):
        for c in range(grid):
            buf = io.BytesIO()
            img.crop((xs[c], ys[r], xs[c + 1], ys[r + 1])).save(buf, "JPEG", quality=JPEG_QUALITY)
            tiles.append(buf.getvalue())
    return tiles


def gen_config(output: str) -> types.GenerateContentConfig:
    common = dict(
        response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_level=THINKING),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    if output == "schema":
        return types.GenerateContentConfig(response_schema=Boats, **common)
    if output == "json":
        return types.GenerateContentConfig(**common)
    raise ValueError(output)


# ---------- 1枚分の呼び出し ----------


@dataclass
class TileResult:
    run_id: str
    grid: int
    mode: str
    output: str
    tile: int
    start_s: float = 0.0  # 1本の開始からの経過秒
    end_s: float = 0.0
    latency_s: float = 0.0  # 最初に送ってから成功するまで（再送の待ちを含む）
    last_attempt_s: float = 0.0  # 成功した1回の所要時間
    attempts: int = 0
    n_429: int = 0
    n_other_retry: int = 0
    error: str = ""
    finish_reason: str = ""
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    cached_tokens: int | None = None
    parse_ok: bool | None = None
    n_boxes: int | None = None
    retry_codes: list[int] = field(default_factory=list)


async def call_tile(client: genai.Client, tile: bytes, output: str, res: TileResult, t0: float) -> dict | None:
    # 先頭に毎回違う文字列を置き、暗黙のキャッシュが当たらないようにする（実際の利用では画像が毎回変わり、キャッシュは当たらないため）
    contents = [
        f"Request id: {uuid.uuid4().hex}",
        types.Part.from_bytes(data=tile, mime_type="image/jpeg"),
        PROMPT if output == "schema" else PROMPT_JSON_MODE,
    ]
    config = gen_config(output)
    res.start_s = time.perf_counter() - t0
    resp = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        res.attempts = attempt
        a0 = time.perf_counter()
        try:
            resp = await client.aio.models.generate_content(model=MODEL, contents=contents, config=config)
            res.last_attempt_s = time.perf_counter() - a0
            break
        except errors.APIError as e:
            if e.code not in RETRY_CODES or attempt == MAX_ATTEMPTS:
                res.error = f"{e.code}: {e.message}"[:300]
                break
            res.retry_codes.append(e.code)
            if e.code == 429:
                res.n_429 += 1
            else:
                res.n_other_retry += 1
            await asyncio.sleep(min(2 ** (attempt - 1), 30) + random.random())
    res.end_s = time.perf_counter() - t0
    res.latency_s = res.end_s - res.start_s
    if resp is None:
        return None

    u = resp.usage_metadata
    if u is not None:
        res.prompt_tokens = u.prompt_token_count
        res.output_tokens = u.candidates_token_count
        res.thinking_tokens = u.thoughts_token_count
        res.cached_tokens = u.cached_content_token_count
    if resp.candidates:
        res.finish_reason = str(resp.candidates[0].finish_reason)
    text = resp.text or ""
    try:
        boats = Boats.model_validate(json.loads(text))
        res.parse_ok, res.n_boxes = True, len(boats.boats)
    except (json.JSONDecodeError, ValidationError):
        res.parse_ok = False
    return {"text": text, "usage": u.model_dump(mode="json") if u else None}


# ---------- 1本（1条件の全タイル） ----------


async def run_condition(client, grid: int, mode: str, output: str, tiles: list[bytes], run_id: str):
    results = [TileResult(run_id, grid, mode, output, i) for i in range(len(tiles))]
    t0 = time.perf_counter()
    if mode == "sequential":
        raws = [await call_tile(client, t, output, r, t0) for t, r in zip(tiles, results)]
    else:
        raws = await asyncio.gather(*(call_tile(client, t, output, r, t0) for t, r in zip(tiles, results)))
    total_s = time.perf_counter() - t0

    raw_dir = RAW / run_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    for r, raw in zip(results, raws):
        (raw_dir / f"tile{r.tile}.json").write_bytes(
            json.dumps({"result": asdict(r), "response": raw}, ensure_ascii=False, indent=1).encode("utf-8")
        )
    return total_s, results


def append_csv(path: Path, rows: list[dict]) -> None:
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)


def summarize_run(run_id, grid, mode, output, rep, total_s, results: list[TileResult]) -> dict:
    def s(attr):
        vals = [getattr(r, attr) for r in results if getattr(r, attr) is not None]
        return sum(vals) if vals else None

    lat = [r.latency_s for r in results]
    return {
        "run_id": run_id,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": MODEL,
        "thinking": THINKING.value,
        "grid": grid,
        "n_tiles": len(results),
        "mode": mode,
        "output": output,
        "concurrency": len(results) if mode == "parallel" else 1,
        "rep": rep,
        "total_s": round(total_s, 3),
        "sum_tile_latency_s": round(sum(lat), 3),
        "max_tile_latency_s": round(max(lat), 3),
        "n_429": s("n_429"),
        "n_other_retry": s("n_other_retry"),
        "n_errors": sum(1 for r in results if r.error),
        "n_parse_fail": sum(1 for r in results if r.parse_ok is False),
        "n_boxes": s("n_boxes"),
        "prompt_tokens": s("prompt_tokens"),
        "output_tokens": s("output_tokens"),
        "thinking_tokens": s("thinking_tokens"),
        "cached_tokens": s("cached_tokens"),
    }


async def run_plan(plan: list[tuple[int, str, str, int]], label: str) -> None:
    client = genai.Client(
        api_key=load_api_key(),
        http_options=types.HttpOptions(timeout=600_000, retry_options=types.HttpRetryOptions(attempts=1)),
    )
    tiles = {g: make_tiles(g) for g in sorted({p[0] for p in plan})}
    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for i, (grid, mode, output, rep) in enumerate(plan, 1):
        run_id = f"{stamp}_{label}_{i:02d}_g{grid}_{mode}_{output}_r{rep}"
        total_s, results = await run_condition(client, grid, mode, output, tiles[grid], run_id)
        row = summarize_run(run_id, grid, mode, output, rep, total_s, results)
        append_csv(RESULTS / "runs.csv", [row])
        append_csv(RESULTS / "tiles.csv", [{k: v for k, v in asdict(r).items() if k != "retry_codes"} for r in results])
        print(
            f"[{i}/{len(plan)}] {grid}x{grid} {mode:10s} {output:6s} rep{rep}: total {total_s:6.1f}s"
            f"  sum {row['sum_tile_latency_s']:6.1f}s  max {row['max_tile_latency_s']:6.1f}s"
            f"  429={row['n_429']} err={row['n_errors']} parse_fail={row['n_parse_fail']}"
            f"  boxes={row['n_boxes']} out_tok={row['output_tokens']} think={row['thinking_tokens']}"
            f" cached={row['cached_tokens']}",
            flush=True,
        )


def shuffled_reps(conditions: list[tuple[int, str, str]], reps: int, seed: int) -> list[tuple[int, str, str, int]]:
    """各回の中で条件の順をランダムにする（時間帯のずれ・キャッシュの偏りを避けるため）。"""
    rng = random.Random(seed)
    plan = []
    for rep in range(1, reps + 1):
        block = conditions[:]
        rng.shuffle(block)
        plan += [(*c, rep) for c in block]
    return plan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pilot", "main"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.what == "pilot":
        # 2x2 の左上の1枚だけ送る
        async def pilot():
            client = genai.Client(
                api_key=load_api_key(),
                http_options=types.HttpOptions(timeout=600_000, retry_options=types.HttpRetryOptions(attempts=1)),
            )
            tile = make_tiles(2)[0]
            res = TileResult("pilot", 2, "sequential", "schema", 0)
            raw = await call_tile(client, tile, "schema", res, time.perf_counter())
            print(json.dumps(asdict(res), ensure_ascii=False, indent=1))
            if raw:
                print("text head:", raw["text"][:300])

        asyncio.run(pilot())
        return

    conds = [
        (1, "sequential", "schema"),  # 分割なし（1枚なので逐次と並列は同じ）
        (2, "sequential", "schema"),
        (2, "parallel", "schema"),
        (3, "sequential", "schema"),
        (3, "parallel", "schema"),
        (2, "parallel", "json"),
    ]
    plan = shuffled_reps(conds, args.reps, args.seed)
    print(f"{len(plan)} runs, seed={args.seed}")
    asyncio.run(run_plan(plan, args.what))


if __name__ == "__main__":
    main()
