#!/usr/bin/env python3
"""静态一致性检查：**块表切片与全局请求号**不能再同时出现在 top-k 调用点。

来由（`dev-docs/ROOT_CAUSE_CANDIDATE_TOPK_2026-11-15.md`）：
2026-11-15 实测到 decode 期持续越界读 —— 调用点传 `block_table[:num_decodes]`（视图，1 行），
而 `token_to_req_indices` 是**全局**请求号（1、2…），内核无掩码按 `req_idx` 读行。

本检查扫描我们自己的 shim 源码，确保：
  1. 若同时出现 `block_table[:` 切片与 `token_to_req_indices`，必须伴随**显式修复或断言**
     （`XIAOTU_FIX_TOPK_FULL_BT` / `_base` / `topk-bounds` 关键字）；
  2. 不得新增第二处“按 num_decodes 切块表交给 topk 内核”却没注释来由的代码。

退出码：0=通过；1=发现可疑点；2=用法错误。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [ROOT / "vllm_xiaotu_moe" / "mainline_shims.py"]

SLICE_RE = re.compile(r"block_table\s*\[\s*:\s*num_decodes\s*\]")
GUARD_KEYS = ("XIAOTU_FIX_TOPK_FULL_BT", "_base", "topk-bounds", "topk_bounds")


def main() -> int:
    problems = 0
    for f in TARGETS:
        if not f.is_file():
            print(f"⚠️ 跳过（不存在）：{f}")
            continue
        lines = f.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines, 1):
            if not SLICE_RE.search(line):
                continue
            # 在 ±25 行窗口里找“修复/断言”关键字
            lo, hi = max(0, i - 25), min(len(lines), i + 25)
            window = "\n".join(lines[lo:hi])
            if not any(k in window for k in GUARD_KEYS):
                print(f"❌ {f.relative_to(ROOT)}:{i} 出现块表切片但附近无修复/断言关键字")
                print(f"   {line.strip()[:110]}")
                problems += 1
    if problems:
        print(f"❌ {problems} 处可疑点（见 {TARGETS[0].name}）")
        return 1
    print("✅ 未发现“切片块表 + 全局请求号”无保护并列")
    return 0


if __name__ == "__main__":
    sys.exit(main())
