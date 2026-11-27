#!/usr/bin/env python3
"""比对两次运行的 `[logits-diag]` 输出，找出**第一个分叉的采样步**。

背景（台账 #581）：`XIAOTU_DIAG_LOGITS=1` 会在每次 `Sampler.forward` 打印
`[logits-diag] call=<n> rows=<行数> amax=<token> amaxv=<值> hash=<指纹>`。
同一 cold prompt 跑两次，把两份日志交给本脚本 ⇒ 直接给出“第几步开始不同”，
从而把验收 A 的非确定性定位到**具体采样步**，而不是猜 kernel。

用法：
    python3 scripts/cmp_logits_diag.py <run_a.log> <run_b.log> [--show 3]

判读：
    分叉出现在 call=1  ⇒ 冷 prefill 的 logits 就已经不同（与 #558 的结论冲突，需重测）
    分叉出现在 call>=2 ⇒ decode 段内部（投机回退 / 索引器 top-k / 采样器 tie-break）
    没有分叉           ⇒ 该 prompt 在本次两跑里是可复现的（加大样本或换 prompt 再看）

退出码：0=一致；1=发现分叉；2=输入不足（任一文件里没有足够的 logits-diag 行）。
"""

from __future__ import annotations

import re
import sys

LINE_RE = re.compile(r"\[logits-diag\]\s+call=(\d+)\s+rows=(\d+)\s+amax=(-?\d+)\s+amaxv=(-?[\d.]+)\s+hash=(-?[\d.]+)")


def parse(path: str) -> list[dict]:
    """抽出该文件里所有 logits-diag 记录（按 call 升序）。"""
    out: list[dict] = []
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                m = LINE_RE.search(line)
                if not m:
                    continue
                out.append(
                    {
                        "call": int(m.group(1)),
                        "rows": int(m.group(2)),
                        "amax": int(m.group(3)),
                        "amaxv": float(m.group(4)),
                        "hash": float(m.group(5)),
                    }
                )
    except FileNotFoundError:
        return []
    out.sort(key=lambda r: r["call"])
    return out


def compare(a: list[dict], b: list[dict]) -> tuple[int, list[str]]:
    """返回 (第一个分叉的 call 或 0, 报告行列表)。"""
    if not a or not b:
        return 0, ["⚠️ 至少一侧没有 logits-diag 记录（探针未开或日志不匹配）"]
    lines: list[str] = []
    n = min(len(a), len(b))
    for i in range(n):
        ra, rb = a[i], b[i]
        if ra["call"] != rb["call"]:
            return ra["call"], [f"⚠️ call 序号对不上：A={ra['call']} B={rb['call']}"]
        if ra["amax"] == rb["amax"] and abs(ra["hash"] - rb["hash"]) < 0.5:
            continue
        lines.append(
            "❌ 第一次分叉 call=%d  rows=%d/%d\n"
            "   A: amax=%d amaxv=%.6f hash=%.1f\n"
            "   B: amax=%d amaxv=%.6f hash=%.1f\n"
            "   Δamaxv=%.6g  Δhash=%.1f"
            % (
                ra["call"], ra["rows"], rb["rows"],
                ra["amax"], ra["amaxv"], ra["hash"],
                rb["amax"], rb["amaxv"], rb["hash"],
                rb["amaxv"] - ra["amaxv"], rb["hash"] - ra["hash"],
            )
        )
        return ra["call"], lines
    if len(a) != len(b):
        lines.append(f"ℹ️ 前 {n} 步一致；两侧记录数不同（A={len(a)} B={len(b)}）")
        return 0, lines
    lines.append(f"✅ 前 {n} 步全部一致（amax 与 hash 均相同）")
    return 0, lines


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    show = 3
    if "--show" in argv:
        i = argv.index("--show")
        try:
            show = int(argv[i + 1])
        except (IndexError, ValueError):
            show = 3
        argv = argv[:i] + argv[i + 2:]
    a, b = parse(argv[1]), parse(argv[2])
    print(f"A: {argv[1]}  ({len(a)} 条)")
    print(f"B: {argv[2]}  ({len(b)} 条)")
    if not a or not b:
        print("⚠️ 输入不足：请确认两侧都设了 XIAOTU_DIAG_LOGITS=1")
        return 2
    call, lines = compare(a, b)
    for ln in lines[:show]:
        print(ln)
    return 1 if call else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
