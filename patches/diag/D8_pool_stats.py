# SPDX-License-Identifier: Apache-2.0
"""D8：**按池**统计 KV 块（临时诊断，2026-11-11）。

## 为什么需要按池

启动日志显示本部署有 **6 个 KV 组**（块大小 32/128/**8**），每组一个独立 `BlockPool`：

```
gid=0..2 layers=11 block_size=32
gid=3    layers=10 block_size=32
gid=4    layers=8  block_size=128
gid=5    layers=3  block_size=8      ← 每条 131K 请求要 16,475 块
```

池总容量按 token 对齐到 1,813,959；D7 只打了**单个池**（当时误以为是唯一池）的数字，
所以“按池”看才可能发现小组的异常。

## 做什么

在 `BlockPool` 的注册与回收两个入口打印**池标识 + 空闲块数 + 总块数**，触发文件
`/tmp/xtu_bp_dbg` 存在时才打印（不改默认行为）。

`id(self) % 10000` 作为池标签，便于把同一池的多行串起来看趋势。

## 用法

```bash
python3 D8_pool_stats.py --check  <vllm 树根>
python3 D8_pool_stats.py --apply  <vllm 树根>
python3 D8_pool_stats.py --revert <vllm 树根>
```
"""

import sys
from pathlib import Path

REL = "vllm/v1/core/block_pool.py"

ANCHOR_FREE = "    def get_num_free_blocks(self) -> int:\n"

# 调用点：注册（cache_full_blocks 入口）与回收（free_blocks 入口）
CALL_CACHE_FULL = (
    "        if num_cached_blocks >= num_full_blocks:\n"
    "            return\n"
)
CACHE_FULL_LINE = '        self._xtu_pool_stats("cache_full")\n'

CALL_FREE = (
    "        # Identify blocks with hash (LRU cache) and without it (never match APC)\n"
)
FREE_LINE = '        self._xtu_pool_stats("free")\n'


BLOCK = '''    # >>> xtu-d8 (诊断 2026-11-11)：按池打印空闲/总块数
    def _xtu_pool_stats(self, tag: str) -> None:
        try:
            import os as _bp_os
            if _bp_os.path.exists("/tmp/xtu_bp_dbg"):
                print(f"[xtu-bp] pool={id(self) % 10000} {tag} "
                      f"free={self.free_block_queue.num_free_blocks} "
                      f"total={self.num_gpu_blocks}", flush=True)
        except Exception:      # noqa: BLE001
            pass
    # <<< xtu-d8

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
    applied = "xtu-d8" in src

    if mode == "--check":
        if applied:
            print("✅ D8 已应用")
            return 0
        ok = (src.count(ANCHOR_FREE) == 1 and src.count(CALL_CACHE_FULL) == 1
              and src.count(CALL_FREE) == 1)
        print("✅ D8 可应用（三处锚点各 1 次）" if ok else
              f"⛔ 锚点计数 free={src.count(ANCHOR_FREE)} "
              f"cache_full={src.count(CALL_CACHE_FULL)} free_call={src.count(CALL_FREE)}")
        return 0 if ok else 1

    if mode == "--apply":
        if applied:
            print("✅ 已是应用状态")
            return 0
        if (src.count(ANCHOR_FREE) != 1 or src.count(CALL_CACHE_FULL) != 1
                or src.count(CALL_FREE) != 1):
            print("⛔ 锚点不唯一，拒绝修改")
            return 1
        out = src.replace(ANCHOR_FREE, BLOCK + ANCHOR_FREE, 1)
        out = out.replace(CALL_CACHE_FULL, CALL_CACHE_FULL + CACHE_FULL_LINE, 1)
        out = out.replace(CALL_FREE, FREE_LINE + CALL_FREE, 1)
        p.write_text(out)
        print("✅ D8 已应用（方法 + 两个调用点）")
        return 0

    if not applied:
        print("✅ 未应用，无需回退")
        return 0
    out = src.replace(BLOCK, "", 1)
    out = out.replace(CACHE_FULL_LINE, "", 1).replace(FREE_LINE, "", 1)
    p.write_text(out)
    print("✅ D8 已回退")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
