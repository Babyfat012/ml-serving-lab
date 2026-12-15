"""D0.4: lọc ảnh phụ. Gán nhãn tay 200 ảnh phụ, rồi chọn ngưỡng CLIP zero-shot theo nhãn đó.

Chạy trên laptop (sau survey_meta.py):
    uv run python ml-serving/scripts/label_images.py prepare   # tải 200 ảnh + tạo trang gán nhãn
    # mở ml-serving/data/labels/index.html, gán nhãn, bấm "Tải labels.csv", lưu vào ml-serving/data/labels/
    uv run python ml-serving/scripts/label_images.py score     # CLIP zero-shot, precision/recall theo ngưỡng
"""
import argparse
import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

DATA = Path(__file__).parent.parent / "data"
OUT = DATA / "labels"
PROMPTS = ["a photo of a product", "an infographic with text"]  # chỉ số 0 = ảnh chụp thật

PAGE = """<!DOCTYPE html><meta charset="utf-8"><title>D0.4 gán nhãn</title>
<style>body{font:16px sans-serif;margin:20px;text-align:center}img{max-height:70vh;max-width:90vw}
.b{font-size:20px;padding:8px 20px;margin:6px}</style>
<p id="pos"></p><img id="im"><p id="lab"></p>
<button class="b" onclick="set('photo')">P: ảnh chụp sản phẩm</button>
<button class="b" onclick="set('other')">O: infographic / sơ đồ / nhiều chữ</button><br>
<button onclick="go(-1)">← trước</button> <button onclick="go(1)">sau →</button>
<button onclick="dl()">Tải labels.csv</button>
<script>
const items = ITEMS, K = 'findit_labels', L = JSON.parse(localStorage[K] || '{}');
let i = items.findIndex(x => !L[x.file]); if (i < 0) i = 0;
function show() {
  const x = items[i]; im.src = 'img/' + x.file;
  pos.textContent = `${i + 1}/${items.length} · đã gán ${Object.keys(L).length}`;
  lab.textContent = L[x.file] ? 'Nhãn: ' + L[x.file] : 'Chưa gán';
}
function set(v) { L[items[i].file] = v; localStorage[K] = JSON.stringify(L); go(1); }
function go(d) { i = Math.min(items.length - 1, Math.max(0, i + d)); show(); }
function dl() {
  const rows = ['file,label'].concat(items.filter(x => L[x.file]).map(x => x.file + ',' + L[x.file]));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows.join('\\n') + '\\n'], {type: 'text/csv'}));
  a.download = 'labels.csv'; a.click();
}
onkeydown = e => ({p: () => set('photo'), o: () => set('other'),
  ArrowLeft: () => go(-1), ArrowRight: () => go(1)})[e.key]?.();
show();
</script>
"""


def fetch(job):
    url, path = job
    try:
        with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:
            path.write_bytes(r.read())
        return True
    except Exception:
        return False


def prepare(n, seed):
    df = pd.read_parquet(DATA / "meta.parquet", columns=["parent_asin", "title", "main_img", "other_imgs"])
    df = df[df["main_img"].notna() & df["title"].notna() & (df["other_imgs"].map(len) > 0)]
    # dư 10% phòng link chết; mỗi sản phẩm một ảnh phụ ngẫu nhiên
    s = df.sample(int(n * 1.1), random_state=seed)
    rng = random.Random(seed)
    pick = [rng.choice(list(imgs)) for imgs in s["other_imgs"]]
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    jobs = [(u, OUT / "img" / f"{k:03d}.jpg") for k, u in enumerate(pick)]
    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(fetch, jobs))
    items = [{"file": p.name, "url": u, "parent_asin": a}
             for (u, p), good, a in zip(jobs, ok, s["parent_asin"]) if good][:n]
    for (u, p), good in zip(jobs, ok):
        if good and p.name not in {x["file"] for x in items}:
            p.unlink()
    (OUT / "items.json").write_text(json.dumps(items, indent=1))
    (OUT / "index.html").write_text(PAGE.replace("ITEMS", json.dumps([{"file": x["file"]} for x in items])))
    print(f"seed={seed}: tải được {sum(ok)}/{len(jobs)} ảnh, giữ {len(items)}")
    print(f"Mở: {OUT / 'index.html'}  (phím P / O, mũi tên để lùi/tới)")


def score():
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    labels = {r["file"]: r["label"] for r in csv.DictReader(open(OUT / "labels.csv"))}
    files = sorted(labels)
    name = "openai/clip-vit-base-patch32"  # đúng model v0
    model, proc = CLIPModel.from_pretrained(name).eval(), CLIPProcessor.from_pretrained(name)
    p_photo = []
    with torch.no_grad():
        for k in range(0, len(files), 32):
            ims = [Image.open(OUT / "img" / f).convert("RGB") for f in files[k:k + 32]]
            x = proc(text=PROMPTS, images=ims, return_tensors="pt", padding=True)
            p_photo += model(**x).logits_per_image.softmax(-1)[:, 0].tolist()

    y = [labels[f] == "photo" for f in files]
    print(f"{len(files)} nhãn: {sum(y)} photo, {len(y) - sum(y)} other")
    print("| ngưỡng p_photo | giữ | precision | recall |\n|---|---|---|---|")
    # điểm softmax của CLIP dồn sát 1.0 → quét ngưỡng theo phân vị của chính p_photo, không theo lưới cố định
    for t in sorted(set(pd.Series(p_photo).quantile([i / 20 for i in range(20)]).round(4))):
        keep = [p >= t for p in p_photo]
        tp = sum(k and t_ for k, t_ in zip(keep, y))
        prec = tp / sum(keep) if sum(keep) else float("nan")
        print(f"| {t:.4f} | {sum(keep)} | {prec:.2f} | {tp / max(sum(y), 1):.2f} |")
    pd.DataFrame({"file": files, "label": [labels[f] for f in files], "p_photo": p_photo}) \
        .to_csv(OUT / "scores.csv", index=False)
    print(f"Chi tiết từng ảnh: {OUT / 'scores.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "score"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    prepare(a.n, a.seed) if a.cmd == "prepare" else score()
