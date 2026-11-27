# SPDX-License-Identifier: Apache-2.0
"""D7：KV 块池**簿记计数器**（临时诊断，2026-11-11）。

## 背景

已证实（台账 #327/#328）：本次“第 8 条退化”只在 **prefix cache 打开**时出现，
但所有请求都报 `cached=0`（没有命中复用），且把 SWA 组排除出前缀缓存**不能**消除它。

⇒ 剩下的位置只有 **3 个全注意力组的 PC 簿记**。本补丁给它加**只读计数器**：

* `cache_full_blocks`：注册了多少块、当前空闲块数；
* `free_blocks`：释放了多少块、当前空闲块数。

触发：`/tmp/xtu_bp_dbg` 存在时才打印（不改默认行为、不影响性能）。

## 判读

* **注册/释放不守恒**（free 数单调下降、或与注册数对不上）⇒ 直接定位到具体分支；
* **守恒** ⇒ 转向组间 `block_hash` 共享。

## 用法

```bash
python3 D7_block_accounting.py --check  <vllm 树根>
python3 D7_block_accounting.py --apply  <vllm 树根>
python3 D7_block_accounting.py --revert <vllm 树根>
```
"""

import sys
from pathlib import Path

REL = "vllm/v1/core/block_pool.py"

MARK_BEGIN = "        # >>> xtu-d7-cache-full"
MARK_END = "        # <<< xtu-d7-cache-full"
FREE_BEGIN = "        # >>> xtu-d7-free"
FREE_END = "        # <<< xtu-d7-free"

CACHE_FULL_ANCHOR = (
    "        if num_cached_blocks >= num_full_blocks:\n"
    "            return\n"
)

CACHE_FULL_BLOCK = '''        # >>> xtu-d7-cache-full (诊断 2026-11-11)
        try:
            import os as _bp_os
            if _bp_os.path.exists("/tmp/xtu_bp_dbg"):
                print(f"[xtu-bp] cache_full n={num_full_blocks - num_cached_blocks} "
                      f"free={self.get_num_free_blocks()}", flush=True)
        except Exception:      # noqa: BLE001
            pass
        # <<< xtu-d7-cache-full
'''

FREE_ANCHOR = (
    "        # Identify blocks with hash (LRU cache) and without it (never match APC)\n"
)

FREE_BLOCK = '''        # >>> xtu-d7-free (诊断 2026-11-11)
        try:
            import os as _bp_os
            _bp_n = len(list(ordered_blocks))
            ordered_blocks = list(ordered_blocks)
            if _bp_os.path.exists("/tmp/xtu_bp_dbg"):
                print(f"[xtu-bp] free n={_bp_n} free={self.get_num_free_blocks()}",
                      flush=True)
        except Exception:      # noqa: BLE001
            ordered_blocks = list(ordered_blocks)
        # <<< xtu-d7-free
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
    applied = "xtu-d7-cache-full" in src

    if mode == "--check":
        if applied:
            print("✅ D7 已应用")
            return 0
        ok = src.count(CACHE_FULL_ANCHOR) == 1 and src.count(FREE_ANCHOR) == 1
        print("✅ D7 可应用（两处锚点各 1 次）" if ok
              else f"⛔ 锚点计数 cache_full={src.count(CACHE_FULL_ANCHOR)} "
                   f"free={src.count(FREE_ANCHOR)}")
        return 0 if ok else 1

    if mode == "--apply":
        if applied:
            print("✅ 已是应用状态")
            return 0
        if src.count(CACHE_FULL_ANCHOR) != 1 or src.count(FREE_ANCHOR) != 1:
            print("⛔ 锚点不唯一，拒绝修改")
            return 1
        s = src.replace(CACHE_FULL_ANCHOR, CACHE_FULL_ANCHOR + CACHE_FULL_BLOCK, 1)
        s = s.replace(FREE_ANCHOR, FREE_BLOCK + FREE_ANCHOR, 1)
        p.write_text(s)
        print("✅ D7 已应用")
        return 0

    if not applied:
        print("✅ 未应用，无需回退")
        return 0
    s = src.replace(CACHE_FULL_BLOCK, "", 1).replace(FREE_BLOCK, "", 1)
    p.write_text(s)
    print("✅ D7 已回退")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
