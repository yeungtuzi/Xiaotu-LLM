# SPDX-License-Identifier: Apache-2.0
"""D10：打印 APC 的 **junction / shared_prefix_boundary**（临时诊断，2026-11-11）。

## 背景

台账 #337：本次退化与 decoder-side SWA bounded replay **无关**（`hit=0`），
而唯一成立的相关性是「prefix cache 打开 ⇒ 第 7–8 条起退化」。

现在 vLLM 有一条**只在 PC 开时存在**的机制：`get_computed_blocks()` 除了返回块，
还返回 `shared_prefix_boundary`（稀疏保留组 —— Mamba / **sliding window** —— 尚未缓存的共享前缀边界），
调度器用它做 junction 协商，**在没有任何“命中”时也可能改变请求的已算 token 数**。

这与“`cached=0` 却被 PC 开关影响”完全吻合，因此先把它打印出来看清楚。

## 做什么

在 `KVCacheManager.get_computed_blocks()` 的 return 之前打印一行（仅当
`/tmp/xtu_junction_dbg` 存在）：

```
[xtu-junction] req=<id尾6位> hit=<num_new_computed_tokens> uncached=<num_uncached> boundary=<shared_prefix_boundary>
```

## 用法

```bash
python3 D10_junction_dbg.py --check  <vllm 树根>
python3 D10_junction_dbg.py --apply  <vllm 树根>
python3 D10_junction_dbg.py --revert <vllm 树根>
```
"""

import sys
from pathlib import Path

REL = "vllm/v1/core/kv_cache_manager.py"

ANCHOR = "        blocks = self.create_kv_cache_blocks(computed_blocks)\n"

BLOCK = '''        # >>> xtu-d10 (诊断 2026-11-11)：APC junction / boundary
        try:
            import os as _j_os
            if _j_os.path.exists("/tmp/xtu_junction_dbg"):
                print(f"[xtu-junction] req={str(getattr(request, 'request_id', '?'))[-6:]} "
                      f"hit={num_new_computed_tokens} uncached={num_uncached} "
                      f"boundary={shared_prefix_boundary} "
                      f"tokens={getattr(request, 'num_tokens', -1)}", flush=True)
        except Exception:      # noqa: BLE001
            pass
        # <<< xtu-d10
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
    applied = "xtu-d10" in src

    if mode == "--check":
        if applied:
            print("✅ D10 已应用")
            return 0
        ok = src.count(ANCHOR) == 1
        print("✅ D10 可应用（锚点 1 次）" if ok else f"⛔ 锚点 {src.count(ANCHOR)} 次")
        return 0 if ok else 1

    if mode == "--apply":
        if applied:
            print("✅ 已是应用状态")
            return 0
        if src.count(ANCHOR) != 1:
            print("⛔ 锚点不唯一，拒绝修改")
            return 1
        p.write_text(src.replace(ANCHOR, BLOCK + ANCHOR, 1))
        print("✅ D10 已应用")
        return 0

    if not applied:
        print("✅ 未应用，无需回退")
        return 0
    p.write_text(src.replace(BLOCK, "", 1))
    print("✅ D10 已回退")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
