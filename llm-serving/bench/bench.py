"""Đo TTFT / TPOT / E2E và throughput của server chuẩn OpenAI (vLLM) theo số request đồng thời.

    uv run python llm-serving/bench/bench.py                       # 1,2,4,8,16,32 request đồng thời, mỗi mức 3 lần
    uv run python llm-serving/bench/bench.py --concurrency 1 --runs 5
    uv run python llm-serving/bench/bench.py --prompt-tokens 1024   # prompt ngẫu nhiên 1024 token, mỗi request một prompt khác
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx

RESULTS = Path(__file__).resolve().parent.parent / "results"
PROMPT = "Giải thích cách một mô hình ngôn ngữ lớn sinh ra văn bản, từng bước một."
FIELDS = ["timestamp", "session", "engine", "engine_version", "model", "concurrency", "run",
          "prompt_tokens", "output_tokens", "ttft_ms", "tpot_ms", "e2e_ms", "batch_tok_s", "gpu_temp_c", "vram_mib", "rtt_ms"]


def p95(xs):
    """Nearest-rank: giá trị nhỏ nhất mà ≥ 95% số mẫu không vượt quá."""
    xs = sorted(xs)
    return xs[math.ceil(0.95 * len(xs)) - 1]


def one_request(client, url, model, max_tokens, prompt_ids=None):
    """prompt_ids=None: chat với PROMPT cố định (S2, S3).
    prompt_ids=[...]: /v1/completions với prompt là danh sách token id → độ dài chính xác, không qua chat template."""
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,  # luôn sinh đủ max_tokens → workload cố định
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if prompt_ids is None:
        payload["messages"] = [{"role": "user", "content": PROMPT}]
        endpoint = "/v1/chat/completions"
    else:
        payload["prompt"] = prompt_ids
        endpoint = "/v1/completions"
    t0 = time.perf_counter()
    t1 = usage = None
    with client.stream("POST", url + endpoint, json=payload) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            # chat: chunk đầu của vLLM chỉ có role, content rỗng → chưa phải token đầu
            if t1 is None and chunk["choices"]:
                ch = chunk["choices"][0]
                if ch.get("text") or ch.get("delta", {}).get("content"):
                    t1 = time.perf_counter()
            if chunk.get("usage"):
                usage = chunk["usage"]
    t2 = time.perf_counter()

    n = usage["completion_tokens"]
    ttft = (t1 - t0) * 1000
    e2e = (t2 - t0) * 1000
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": n,
        "ttft_ms": round(ttft, 2),
        "tpot_ms": round((e2e - ttft) / (n - 1), 3),
        "e2e_ms": round(e2e, 2),
    }


def random_prompt(rng, n):
    # token id thường của các model phổ biến đều nằm trong [1000, 100000); tránh token đặc biệt ở cuối vocab.
    # Mỗi request một prompt ngẫu nhiên riêng → không trùng prefix → prefix caching không làm TTFT thấp giả.
    return [rng.randrange(1000, 100000) for _ in range(n)]


def batch(pool, client, args, c, rng):
    """Gửi c request cùng lúc. Trả về kết quả từng request + throughput cả lô (token/s)."""
    prompts = [random_prompt(rng, args.prompt_tokens) if args.prompt_tokens else None for _ in range(c)]
    t0 = time.perf_counter()
    futures = [pool.submit(one_request, client, args.url, args.model, args.max_tokens, p) for p in prompts]
    results = [f.result() for f in futures]
    wall = time.perf_counter() - t0
    return results, sum(r["output_tokens"] for r in results) / wall


def machine_clean(min_avail_gib=6):
    """Quy tắc đo trong PLAN.md: RAM khả dụng ≥ 6 GiB, swap không hoạt động (không có trang vào/ra trong 1 s)."""
    mem = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    avail = int(mem["MemAvailable"].split()[0]) / 2**20

    def swap_io():
        v = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
        return int(v["pswpin"]) + int(v["pswpout"])

    before = swap_io()
    time.sleep(1)
    swapping = swap_io() - before
    problems = []
    if avail < min_avail_gib:
        problems.append(f"RAM khả dụng {avail:.1f} GiB < {min_avail_gib} GiB")
    if swapping:
        problems.append(f"swap đang hoạt động ({swapping} trang/s)")
    return problems


def prefix_cache_hits(client, url):
    """Số token trúng prefix cache (chỉ vLLM có). None nếu engine không có metric này."""
    try:
        for line in client.get(f"{url}/metrics").text.splitlines():
            if line.startswith("vllm:prefix_cache_hits_total"):
                return float(line.split()[-1])
    except httpx.HTTPError:
        pass
    return None


def has_gpu():
    """Máy này có chạy engine không. Trên VM (S9) thì không: bỏ qua kiểm tra máy sạch và số đo GPU."""
    return shutil.which("nvidia-smi") is not None


def rtt_ms(client, url, n=20):
    """Thời gian 1 vòng HTTP tới server (GET /version, gần như không tốn thời gian xử lý). Trung vị n lần."""
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        client.get(f"{url}/version")
        ts.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(ts), 2)


def gpu_stats():
    """(nhiệt độ °C, VRAM đang dùng MiB) của GPU 0; ("", "") nếu máy này không có GPU."""
    if not has_gpu():
        return "", ""
    out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        return "", ""
    temp, vram = out.stdout.splitlines()[0].split(",")
    return int(temp), int(vram)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--engine", default="vllm")
    ap.add_argument("--concurrency", default="1,2,4,8,16,32", help="các mức, cách nhau bởi dấu phẩy")
    ap.add_argument("--runs", type=int, default=3, help="số lần đo mỗi mức")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--prompt-tokens", type=int, default=0, help="0 = prompt chat cố định; N = prompt ngẫu nhiên N token")
    ap.add_argument("--seed", type=int, help="mặc định ngẫu nhiên: mỗi lần chạy một bộ prompt mới, không trúng cache của lần trước")
    ap.add_argument("--out", default=str(RESULTS / "results.csv"))
    ap.add_argument("--force", action="store_true", help="đo dù máy chưa sạch")
    ap.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY"), help="mặc định lấy từ biến môi trường VLLM_API_KEY")
    args = ap.parse_args()
    levels = [int(x) for x in args.concurrency.split(",")]

    problems = machine_clean() if has_gpu() else []
    if not has_gpu():
        print("Máy này không có GPU (không phải máy chạy engine): bỏ qua kiểm tra máy sạch. Tự kiểm tra máy engine.")
    if problems:
        print("Máy chưa sạch: " + "; ".join(problems))
        if not args.force:
            raise SystemExit("Dừng. Dọn máy rồi chạy lại, hoặc thêm --force (số đo sẽ kém tin cậy).")

    out = Path(args.out)
    if out.exists() and out.open().readline().strip().split(",") != FIELDS:
        raise SystemExit(f"{out} có header khác FIELDS. Đổi tên file cũ rồi chạy lại.")
    new_file = not out.exists()
    session = datetime.now().isoformat(timespec="seconds")
    rng = random.Random(args.seed)

    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    with httpx.Client(timeout=300, headers=headers) as client, \
            ThreadPoolExecutor(max_workers=max(levels)) as pool, \
            out.open("a", newline="") as f:
        version = client.get(f"{args.url}/version").json().get("version", "")
        rtt = rtt_ms(client, args.url)
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()

        for _ in range(args.warmup):
            batch(pool, client, args, max(levels), rng)

        print(f"session {session} | {args.engine} {version} | {args.model} | RTT {rtt} ms")
        hits_before = prefix_cache_hits(client, args.url)
        for c in levels:
            per_run = []
            for run in range(1, args.runs + 1):
                temp, _ = gpu_stats()
                results, tok_s = batch(pool, client, args, c, rng)
                _, vram = gpu_stats()
                for m in results:
                    assert m["output_tokens"] == args.max_tokens, f"sinh {m['output_tokens']} token, cần {args.max_tokens}"
                    assert not args.prompt_tokens or m["prompt_tokens"] == args.prompt_tokens, m
                    w.writerow({"timestamp": datetime.now().isoformat(timespec="seconds"), "session": session,
                                "engine": args.engine, "engine_version": version, "model": args.model,
                                "concurrency": c, "run": run, **m,
                                "batch_tok_s": round(tok_s, 1), "gpu_temp_c": temp, "vram_mib": vram, "rtt_ms": rtt})
                f.flush()
                per_run.append((tok_s, results))

            # trung vị của 3 lần: throughput theo lô; TTFT/TPOT theo từng request gộp lại
            all_req = [m for _, rs in per_run for m in rs]
            ttft = [m["ttft_ms"] for m in all_req]
            print(f"c={c:3d} | {statistics.median(t for t, _ in per_run):7.1f} tok/s | "
                  f"TTFT p50 {statistics.median(ttft):7.1f} ms, p95 {p95(ttft):7.1f} ms | "
                  f"TPOT p50 {statistics.median(m['tpot_ms'] for m in all_req):6.2f} ms | GPU {temp}°C {vram} MiB")

        hits_after = prefix_cache_hits(client, args.url)
        if args.prompt_tokens and hits_before is not None and hits_after > hits_before:
            print(f"CẢNH BÁO: {hits_after - hits_before:.0f} token trúng prefix cache trong lúc đo → TTFT thấp giả.")


if __name__ == "__main__":
    main()
