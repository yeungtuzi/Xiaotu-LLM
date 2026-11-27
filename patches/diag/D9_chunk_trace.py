# SPDX-License-Identifier: Apache-2.0
"""D9：记录每条请求的 **chunk 边界序列**（临时诊断，2026-11-11）。

## 背景

台账 #332 之后，13 项因素都被否证；唯一还成立的是“PC 开 ⇒ 第 7–8 条退化”，
而块层面**完全干净**（无泄漏、无别名、`cached=0`）。剩下的唯一量是：

> **同一条 prompt 在不同请求序号下，被切成的 chunk 序列是否不同。**

## 做什么

在 `Scheduler` 里，每当给某请求排 `num_new_tokens` 个 token 时打印一行
（仅当 `/tmp/xtu_chunk_dbg` 存在）：

```
[xtu-chunk] req=<id前8位> new=<num_new_tokens> computed=<num_computed_tokens> path=<prefill|resume>
```

## 判读

* 第 1 条与第 k 条的 `new` 序列**不同** ⇒ 差异在分批，顺着 batch/attention 元数据查；
* **相同** ⇒ 分批无关，回到“同 chunk 内 kernel 选择”。

## 用法

```bash
python3 D9_chunk_trace.py --check  <vllm 树根>
python3 D9_chunk_trace.py --apply  <vllm 树根>
python3 D9_chunk_trace.py --revert <vllm 树根>
```
"""

import sys
from pathlib import Path

REL = "vllm/v1/core/sched/scheduler.py"

# 锚点改到 SchedulerOutput 构造之前 —— 这里能拿到**本步完整的** num_scheduled_tokens
ANCHOR_MAIN = (
    "        scheduler_output = SchedulerOutput(\n"
)

MAIN_BLOCK = '''        # >>> xtu-d9 (诊断 2026-11-11)：本步完整的 chunk 划分
        try:
            import os as _ck_os
            if _ck_os.path.exists("/tmp/xtu_chunk_dbg"):
                _ck_items = sorted(num_scheduled_tokens.items(),
                                   key=lambda kv: -kv[1])
                _ck_txt = " ".join(f"{str(k)[-6:]}:{v}" for k, v in _ck_items[:4])
                print(f"[xtu-chunk] total={total_num_scheduled_tokens} "
                      f"reqs={len(num_scheduled_tokens)} {_ck_txt}", flush=True)
        except Exception:      # noqa: BLE001
            pass
        # <<< xtu-d9
'''


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in ("--check", "--apply", "--revert"):
        print(__doc__)
        return 2
    mode, root = sys.argv[1], Path(sys.argv[2])
    p = root / REL
    if not p.is_file():
        print(f"⛔ 找不到 {p}")
        return 2
    src = p.read_text()
    applied = "xtu-d9" in src

    if mode == "--check":
        if applied:
            print("✅ D9 已应用")
            return 0
        ok = src.count(ANCHOR_MAIN) == 1
        print("✅ D9 可应用（锚点 1 次）" if ok else f"⛔ 锚点 {src.count(ANCHOR_MAIN)} 次")
        return 0 if ok else 1

    if mode == "--apply":
        if applied:
            print("✅ 已是应用状态")
            return 0
        if src.count(ANCHOR_MAIN) != 1:
            print("⛔ 锚点不唯一，拒绝修改")
            return 1
        p.write_text(src.replace(ANCHOR_MAIN, MAIN_BLOCK + ANCHOR_MAIN, 1))
        print("✅ D9 已应用")
        return 0

    if not applied:
        print("✅ 未应用，无需回退")
        return 0
    p.write_text(src.replace(MAIN_BLOCK, "", 1))
    print("✅ D9 已回退")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
