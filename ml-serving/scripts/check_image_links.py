"""D0.3: lấy ngẫu nhiên 1.000 link ảnh MAIN (seed cố định), tối đa 8 request song song, đếm % trả 200.

Chạy trên laptop (sau survey_meta.py):  uv run python ml-serving/scripts/check_image_links.py
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd

META = Path(__file__).parent.parent / "data" / "meta.parquet"


def status(url):
    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=20) as r:
            r.read()  # đọc hết: 200 mà body rỗng/hỏng vẫn tính là lỗi bên dưới
            return r.status
    except HTTPError as e:
        return e.code
    except Exception as e:  # timeout, DNS, reset…
        return type(e).__name__


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    urls = pd.read_parquet(META, columns=["main_img"])["main_img"].dropna()
    sample = urls.sample(a.n, random_state=a.seed).tolist()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(status, sample))
    c = Counter(res)
    print(f"seed={a.seed}, n={a.n}, workers={a.workers}")
    print(f"Link sống (200): {c[200]}/{a.n} = {100 * c[200] / a.n:.1f}%")
    print("Phân bố:", dict(c.most_common()))
