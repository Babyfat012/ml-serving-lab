"""Vẽ throughput / TTFT / TPOT theo số request đồng thời cho một session của bench.py.

    uv run python llm-serving/bench/plot.py                 # session mới nhất trong results.csv
    uv run python llm-serving/bench/plot.py --session 2026-12-14T16:30:00
"""
import argparse
import csv
import statistics
from collections import defaultdict

import matplotlib.pyplot as plt

from bench import RESULTS, p95

BLUE, ORANGE = "#257de0", "#f47230"      # dataviz palette slot 1, 2
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
SLO_TTFT_P95_MS, SLO_TPOT_P50_MS = 1000, 50  # SLO tạm trong PLAN.md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(RESULTS / "results.csv"))
    ap.add_argument("--session")
    ap.add_argument("--out", default=str(RESULTS / "plot.png"))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    session = args.session or max(r["session"] for r in rows)
    rows = [r for r in rows if r["session"] == session and r["batch_tok_s"]]
    if not rows:
        raise SystemExit(f"Không có dữ liệu nhiều mức cho session {session}")

    by_c = defaultdict(list)
    for r in rows:
        by_c[int(r["concurrency"])].append(r)
    cs = sorted(by_c)

    def runs_tok_s(rs):  # mỗi lần đo có 1 giá trị throughput, lặp lại trên mọi dòng của lần đó
        return statistics.median({r["run"]: float(r["batch_tok_s"]) for r in rs}.values())

    tok_s = [runs_tok_s(by_c[c]) for c in cs]
    ttft50 = [statistics.median(float(r["ttft_ms"]) for r in by_c[c]) for c in cs]
    ttft95 = [p95([float(r["ttft_ms"]) for r in by_c[c]]) for c in cs]
    tpot50 = [statistics.median(float(r["tpot_ms"]) for r in by_c[c]) for c in cs]

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    def style(ax, title, ylabel):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xscale("log", base=2)
        ax.set_xticks(cs, [str(c) for c in cs])
        ax.minorticks_off()
        ax.set_xlabel("số request đồng thời")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    def slo(ax, y, label):
        ax.set_ylim(top=max(ax.get_ylim()[1], y * 1.15))  # đường SLO luôn nằm trong khung
        ax.axhline(y, color=TEXT2, linewidth=1, linestyle="--")
        ax.text(cs[0], y, f" {label}", va="bottom", color=TEXT2, fontsize=9)

    def line(ax, ys, color, label=None, end_label=True):
        ax.plot(cs, ys, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2, label=label)
        if not end_label:
            return
        ax.annotate(f"{ys[-1]:.0f}" if ys[-1] >= 100 else f"{ys[-1]:.1f}", (cs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT)

    ax = axes[0]
    line(ax, tok_s, BLUE)
    style(ax, "Throughput", "token/s (cả lô)")

    ax = axes[1]
    line(ax, ttft50, BLUE, "p50", end_label=False)  # sát p95 ở cuối → chỉ ghi số p95
    line(ax, ttft95, ORANGE, "p95")
    style(ax, "TTFT", "ms")
    if max(ttft95) > 0.3 * SLO_TTFT_P95_MS:
        slo(ax, SLO_TTFT_P95_MS, "SLO p95 ≤ 1 s")
    ax.legend(frameon=False)

    ax = axes[2]
    line(ax, tpot50, BLUE)
    style(ax, "TPOT p50", "ms/token")
    if max(tpot50) > 0.3 * SLO_TPOT_P50_MS:
        slo(ax, SLO_TPOT_P50_MS, "SLO p50 ≤ 50 ms")

    r0 = rows[0]
    fig.suptitle(f"{r0['engine']} {r0['engine_version']} · {r0['model']} · "
                 f"prompt {r0['prompt_tokens']} → {r0['output_tokens']} token · session {session}",
                 x=0.01, ha="left", color=TEXT2, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, facecolor="white")
    print(f"đã lưu {args.out}")
    for c, t, a, b, d in zip(cs, tok_s, ttft50, ttft95, tpot50):
        print(f"c={c:3d} | {t:7.1f} tok/s | TTFT p50 {a:7.1f} p95 {b:7.1f} ms | TPOT p50 {d:6.2f} ms")


if __name__ == "__main__":
    main()
