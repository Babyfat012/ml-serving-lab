"""Chốt catalog, tạo tập đánh giá E1 (chữ → sản phẩm), E2 (ảnh → sản phẩm), chia train/val/test.

Chạy trên laptop (sau survey_meta.py và label_images.py score):
    uv run python ml-serving/scripts/build_eval_sets.py
    # rồi mở ml-serving/data/e2_audit/index.html, kiểm 200 ảnh E2 ngẫu nhiên, lưu labels.csv vào đó
    uv run python ml-serving/scripts/build_eval_sets.py --audit   # đo tỉ lệ infographic còn sót trong E2
    uv run python ml-serving/scripts/build_eval_sets.py --audit labels_claude.csv   # bản Claude kiểm

Mọi bước lấy mẫu dùng cùng một seed, chạy lại ra đúng các file như cũ.
"""
import argparse
import csv
import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from label_images import DATA, PAGE, fetch, predict

N_E1 = N_E2 = N_VAL = 2000
PROBE_THRESHOLD = 0.998  # chọn trên 200 nhãn tay: precision khoảng 0.98, recall khoảng 0.45 (xem docs/data-prep.md)
E2_POOL = 12_000         # số sản phẩm thử lấy ảnh phụ; khoảng 25% qua bộ lọc → dư cho 2.000
AUDIT_N = 200


def build_catalog(size):
    df = pd.read_parquet(DATA / "meta.parquet")
    df = df[df["main_img"].notna() & df["title"].notna()]
    # thứ tự cố định: nhiều đánh giá trước, hòa thì theo parent_asin
    df = df.sort_values(["rating_number", "parent_asin"], ascending=[False, True]).head(size).reset_index(drop=True)
    df.insert(0, "id", range(len(df)))  # id = vị trí trong index faiss
    df["cat2"] = df["categories"].map(lambda c: c[1] if len(c) > 1 else None)
    return df


def short_title(title, store):
    """Truy vấn E1: bỏ thương hiệu, bỏ mã model (token có cả chữ và số), giữ 8 từ đầu."""
    t = title
    if isinstance(store, str) and store:  # store có thể là NaN
        t = re.sub(re.escape(store), " ", t, flags=re.I)
    words = []
    for w in t.split():
        w = w.strip(",.;:|()[]{}\"'/-–—+&")
        if not re.search(r"[A-Za-z0-9]", w):  # chỉ có dấu
            continue
        if re.search(r"[A-Za-z]", w) and re.search(r"\d", w):  # có cả chữ và số → mã model (B08X, XPS13, 4K…)
            continue
        words.append(w)  # số đơn thuần (32, 55, 3) giữ lại: người ta vẫn gõ "32 inch"
    words = words[:8]
    while words and words[-1].lower() in TRAILING:  # cắt 8 từ hay để lại "… USB to"
        words.pop()
    return " ".join(words)


TRAILING = {"to", "for", "with", "and", "or", "in", "of", "the", "a", "w", "by", "on"}


def check_short_title():
    assert short_title("VIVO 32 to 55 inch TV Wall Mount for Flat Screens, Fixed", "VIVO") == "32 to 55 inch TV Wall Mount"  # cắt 8 từ rồi bỏ "for" ở cuối
    assert short_title("USB Type C Cable Fast Charging [3-Pack 3ft], DDIYYI USB to USB C", "DDIYYI") == "USB Type C Cable Fast Charging USB"  # "3-Pack", "3ft" là chữ + số
    assert short_title("Samson SR350 Over Ear Stereo Headphones, (SASR350) ,Black", "Samson") == "Over Ear Stereo Headphones Black"
    assert short_title("Thunderbolt to Gigabit Ethernet Adapter", float("nan")) == "Thunderbolt to Gigabit Ethernet Adapter"


def build_e1(cat, exclude, rng):
    pool = cat[~cat["parent_asin"].isin(exclude)].copy()
    pool["query"] = [short_title(t, s) for t, s in zip(pool["title"], pool["store"])]
    pool = pool[pool["query"].str.split().map(len) >= 3]  # ít hơn 3 từ thì quá mơ hồ để làm đề
    e1 = pool.sample(N_E1, random_state=rng.randrange(2**31))
    return e1[["id", "parent_asin", "query", "title", "cat2"]].reset_index(drop=True)


def embed(paths):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    name = "openai/clip-vit-base-patch32"
    model, proc = CLIPModel.from_pretrained(name).eval(), CLIPProcessor.from_pretrained(name)
    out = []
    with torch.no_grad():
        for k in range(0, len(paths), 64):
            ims = [Image.open(p).convert("RGB") for p in paths[k:k + 64]]
            f = model.get_image_features(**proc(images=ims, return_tensors="pt")).pooler_output
            out.append(f / f.norm(dim=-1, keepdim=True))  # giống image_embeds lúc train probe
    return torch.cat(out)


def build_e2(cat, rng):
    import torch

    pool = cat[cat["other_imgs"].map(len) > 0].sample(E2_POOL, random_state=rng.randrange(2**31))
    pick = random.Random(rng.randrange(2**31))
    urls = [pick.choice(list(imgs)) for imgs in pool["other_imgs"]]
    img_dir = DATA / "e2_img"
    img_dir.mkdir(exist_ok=True)
    paths = [img_dir / f"{a}.jpg" for a in pool["parent_asin"]]
    todo = [(u, p) for u, p in zip(urls, paths) if not p.exists()]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(fetch, todo))
    ok = [p.exists() for p in paths]
    print(f"E2: tải {sum(ok)}/{len(paths)} ảnh phụ")

    pool = pool.assign(query_img=urls, path=paths)[ok]
    probe = torch.load(DATA / "labels" / "probe.pt")
    pool["p_photo"] = predict(probe, embed(pool["path"].tolist())).tolist()
    passed = pool[pool["p_photo"] >= PROBE_THRESHOLD]
    print(f"E2: {len(passed)}/{len(pool)} ảnh qua bộ lọc ({100 * len(passed) / len(pool):.1f}%)")
    assert len(passed) >= N_E2, "không đủ ảnh qua bộ lọc, tăng E2_POOL"
    e2 = passed.sample(N_E2, random_state=rng.randrange(2**31))
    return e2[["id", "parent_asin", "query_img", "p_photo", "title", "cat2"]].reset_index(drop=True)


def write_audit(e2, rng):
    """Trang kiểm tay 200 ảnh E2 ngẫu nhiên, cùng giao diện với trang gán nhãn."""
    out = DATA / "e2_audit"
    (out / "img").mkdir(parents=True, exist_ok=True)
    s = e2.sample(AUDIT_N, random_state=rng.randrange(2**31))
    items = []
    for a in s["parent_asin"]:
        f = f"{a}.jpg"
        (out / "img" / f).write_bytes((DATA / "e2_img" / f).read_bytes())
        items.append({"file": f})
    page = PAGE.replace("ITEMS", json.dumps(items)).replace("msl_labels", "msl_e2_audit")
    (out / "index.html").write_text(page)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_cats(cat, name, df):
    a = cat["cat2"].value_counts(normalize=True).head(8)
    b = df["cat2"].value_counts(normalize=True)
    print(f"\n{name}: % danh mục cấp 2 so với catalog")
    for c in a.index:
        print(f"  {c[:40]:40s} catalog {100 * a[c]:5.1f}%   {name} {100 * b.get(c, 0):5.1f}%")


def main(size, seed):
    check_short_title()
    rng = random.Random(seed)
    cat = build_catalog(size)
    cat.to_parquet(DATA / "catalog.parquet", index=False)
    print(f"Catalog: {len(cat):,} sản phẩm, rating_number thấp nhất {cat['rating_number'].min()}")
    print(cat["cat2"].value_counts(normalize=True).head(10).mul(100).round(1).to_string())

    e2 = build_e2(cat, rng)
    e1 = build_e1(cat, set(e2["parent_asin"]), rng)  # E1 và E2 không trùng sản phẩm
    e1.to_parquet(DATA / "e1.parquet", index=False)
    e2.to_parquet(DATA / "e2.parquet", index=False)
    compare_cats(cat, "E1", e1)
    compare_cats(cat, "E2", e2)

    print("\nE1: 20 truy vấn ngẫu nhiên")
    for q, t in e1.sample(20, random_state=seed)[["query", "title"]].values:
        print(f"  {q!r:60s} ← {t[:70]}")

    test = set(e1["parent_asin"]) | set(e2["parent_asin"])
    rest = cat[~cat["parent_asin"].isin(test)]
    val = set(rest.sample(N_VAL, random_state=rng.randrange(2**31))["parent_asin"])
    train = set(rest["parent_asin"]) - val
    files = ["catalog.parquet", "e1.parquet", "e2.parquet"]
    splits = {
        "seed": seed, "catalog_size": len(cat), "probe_threshold": PROBE_THRESHOLD,
        "sha256": {f: sha256(DATA / f) for f in files},
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "val": sorted(val), "test": sorted(test),  # train = catalog trừ val và test
    }
    (DATA / "splits.json").write_text(json.dumps(splits, indent=1))
    print(f"\nChia tập: train {len(train):,} · val {len(val):,} · test {len(test):,} (E1 ∪ E2)")
    for f in files:
        print(f"  sha256 {f}: {splits['sha256'][f]}")

    write_audit(e2, rng)
    print(f"\nKiểm tay E2: mở {DATA / 'e2_audit' / 'index.html'}, lưu labels.csv vào {DATA / 'e2_audit'}")


def audit(name):
    rows = list(csv.DictReader(open(DATA / "e2_audit" / name)))
    bad = sum(r["label"] == "other" for r in rows)
    n = len(rows)
    # khoảng Wilson 95%: đúng cả khi tỉ lệ gần 0 (khoảng ±1.96·se thì không)
    z, p = 1.96, bad / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / (1 + z * z / n)
    print(f"E2 kiểm {n} ảnh: {bad} infographic còn sót = {100 * p:.1f}% (khoảng tin cậy 95%: {100 * (mid - half):.1f}–{100 * (mid + half):.1f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=200_000, help="500000 nếu VM được nâng x2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--audit", nargs="?", const="labels.csv", help="file nhãn trong data/e2_audit/ (mặc định labels.csv)")
    a = ap.parse_args()
    audit(a.audit) if a.audit else main(a.size, a.seed)
