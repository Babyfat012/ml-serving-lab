"""D0.2: đọc stream meta_Electronics.jsonl.gz → ml-serving/data/meta.parquet, in thống kê.

Chạy trên laptop:  uv run python ml-serving/scripts/survey_meta.py
Chỉ in lại thống kê (đã có parquet):  uv run python ml-serving/scripts/survey_meta.py --stats-only
"""
import argparse
import gzip
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(__file__).parent.parent / "data"
RAW = DATA / "raw" / "meta_Electronics.jsonl.gz"
OUT = DATA / "meta.parquet"
CHUNK = 100_000

SCHEMA = pa.schema([
    ("parent_asin", pa.string()),
    ("title", pa.string()),
    ("store", pa.string()),
    ("main_category", pa.string()),
    ("categories", pa.list_(pa.string())),
    ("price", pa.float64()),
    ("average_rating", pa.float64()),
    ("rating_number", pa.int64()),
    ("main_img", pa.string()),             # link 'large' của ảnh MAIN, None nếu không có
    ("other_imgs", pa.list_(pa.string())),  # link 'large' của ảnh phụ (PT01…)
])


def parse_price(p):
    """price trong dataset lúc là số, lúc là chuỗi ('$19.99', '—', 'None'), lúc null."""
    if p is None:
        return None
    try:
        v = float(str(p).replace("$", "").replace(",", "").strip())
    except ValueError:
        return None
    return v if v > 0 else None


def row(d):
    main, others = None, []
    for im in d.get("images") or []:
        url = im.get("large")
        if not url:
            continue
        if im.get("variant") == "MAIN" and main is None:
            main = url
        else:
            others.append(url)
    return {
        "parent_asin": d.get("parent_asin"),
        "title": (d.get("title") or "").strip() or None,
        "store": d.get("store"),
        "main_category": d.get("main_category"),
        "categories": d.get("categories") or [],
        "price": parse_price(d.get("price")),
        "average_rating": d.get("average_rating"),
        "rating_number": d.get("rating_number") or 0,
        "main_img": main,
        "other_imgs": others,
    }


def build(raw):
    n = bad = 0
    buf = []
    with gzip.open(raw, "rt", encoding="utf-8") as f, pq.ParquetWriter(OUT, SCHEMA) as w:
        for line in f:
            try:
                buf.append(row(json.loads(line)))
            except (json.JSONDecodeError, AttributeError, TypeError):
                bad += 1
                continue
            if len(buf) == CHUNK:
                w.write_table(pa.Table.from_pylist(buf, SCHEMA))
                n += len(buf)
                buf = []
                print(f"  {n:,} dòng", flush=True)
        if buf:
            w.write_table(pa.Table.from_pylist(buf, SCHEMA))
            n += len(buf)
    print(f"Ghi {OUT}: {n:,} dòng, {bad} dòng lỗi JSON")


def pct(x):
    return f"{100 * x:.1f}%"


def stats():
    df = pd.read_parquet(OUT)
    n = len(df)
    n_other = df["other_imgs"].map(len)
    print(f"\n## Tổng quan ({n:,} sản phẩm, {df['parent_asin'].nunique():,} parent_asin khác nhau)")
    print(f"| Chỉ số | Giá trị |\n|---|---|")
    print(f"| Có tiêu đề | {pct(df['title'].notna().mean())} |")
    print(f"| Có ảnh MAIN | {pct(df['main_img'].notna().mean())} |")
    print(f"| Có MAIN + ≥ 1 ảnh phụ | {pct((df['main_img'].notna() & (n_other > 0)).mean())} |")
    print(f"| Có giá | {pct(df['price'].notna().mean())} |")
    print(f"| Có danh mục | {pct((df['categories'].map(len) > 0).mean())} |")
    print(f"| Có MAIN + tiêu đề (ứng viên catalog) | {pct((df['main_img'].notna() & df['title'].notna()).mean())} |")

    print("\n## rating_number")
    r = df["rating_number"]
    print("| Ngưỡng | Số sản phẩm ≥ ngưỡng |\n|---|---|")
    for t in (1, 10, 50, 100, 1000, 10000):
        print(f"| ≥ {t:,} | {(r >= t).sum():,} |")
    cand = df[df["main_img"].notna() & df["title"].notna()].sort_values("rating_number", ascending=False)
    for k in (100_000, 200_000, 500_000):
        if len(cand) >= k:
            print(f"Ứng viên thứ {k:,} có rating_number = {cand['rating_number'].iloc[k - 1]:,}")

    print("\n## Giá (sản phẩm có giá)")
    print(df["price"].describe(percentiles=[.1, .5, .9, .99]).round(2).to_string())

    for lvl in (1, 2):
        c = df["categories"].map(lambda x: x[lvl] if len(x) > lvl else None)
        print(f"\n## Danh mục cấp {lvl + 1}: {c.nunique()} giá trị, top 15")
        print(c.value_counts().head(15).to_string())

    words = df["title"].dropna().str.split().map(len)
    print("\n## Độ dài tiêu đề (số từ)")
    print(words.describe(percentiles=[.1, .5, .9, .99]).round(1).to_string())
    print("\n## Số ảnh phụ mỗi sản phẩm")
    print(n_other.describe(percentiles=[.5, .9]).round(1).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--raw", type=Path, default=RAW)
    a = ap.parse_args()
    if not a.stats_only:
        build(a.raw)
    stats()
