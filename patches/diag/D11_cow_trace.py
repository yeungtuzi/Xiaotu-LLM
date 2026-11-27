# SPDX-License-Identifier: Apache-2.0
"""D11：部分命中 **写时复制（CoW）** 的只读追踪（临时诊断，2026-11-11）。

## 为什么盯它

`vllm/v1/core/single_type_kv_cache_manager.py` 有一套“部分命中 ⇒ 写时复制”的新机制：

* `cache_partial_block()` 把**未对齐的块尾**注册成 partial hash，并记下
  `_partial_hit_reqs[req] = (block_idx, source_block)`；
* 下一次分配时 `_apply_cow(...)` 把源块复制到 cow 块，避免污染共享块。

这条机制：

* **只在 `enable_caching=True`（前缀缓存开）时存在**；
* 触发条件要求 `block_size != hash_block_size` 且 `num_tokens % hash_block_size == 0`
  —— 我们这套部署有 3 种块大小（8 / 32 / 128），天然满足“块大小 ≠ 哈希大小”；
* 一旦 CoW 有缺陷（复制错块、复制不全、cow 块被再次共享），就会**静默写出错误的 KV**，
  而且**完全不会产生“命中”计数** —— 与 `cached=0 / hit=0` 但 KV 全错的现象吻合。

## 做什么

两处只读打印（触发文件 `/tmp/xtu_cow_dbg` 存在时）：

```
[xtu-cow] register req=<id尾6位> block_idx=<i> src_block=<bid> tokens=<n>
[xtu-cow] apply    req=<id尾6位> block_idx=<i> src=<bid> dst=<bid>
```

## 用法

```bash
python3 D11_cow_trace.py --check  <vllm 树根>
python3 D11_cow_trace.py --apply  <vllm 树根>
python3 D11_cow_trace.py --revert <vllm 树根>
```
"""

import sys
from pathlib import Path

REL = "vllm/v1/core/single_type_kv_cache_manager.py"

ANCHOR_REG = (
    "            self._partial_hit_reqs[request.request_id] = (block_idx, source_block)\n"
)

REG_BLOCK = '''            # >>> xtu-d11 (诊断 2026-11-11)：partial block 注册
            try:
                import os as _cow_os
                if _cow_os.path.exists("/tmp/xtu_cow_dbg"):
                    print(f"[xtu-cow] register req={str(request.request_id)[-6:]} "
                          f"block_idx={block_idx} src_block={getattr(source_block, 'block_id', -1)} "
                          f"tokens={num_tokens} bs={self.block_size}", flush=True)
            except Exception:      # noqa: BLE001
                pass
            # <<< xtu-d11
'''

ANCHOR_COW = "    def _apply_cow(\n"

# apply 调用点：_apply_cow 里把 cow 块接手之后打印
ANCHOR_CALL = (
    "        req_blocks[block_idx] = cow_block\n"
    "        self._pending_cow_copies.append((source_block, cow_block))\n"
    "        cow_block.ref_cnt += 1\n"
)
CALL_LINE = ('        self._xtu_cow_note(request_id, block_idx, source_block, cow_block)\n')

COW_BLOCK = '''    # >>> xtu-d11 (诊断 2026-11-11)
    def _xtu_cow_note(self, request_id, block_idx, src, dst) -> None:
        try:
            import os as _cow_os
            if _cow_os.path.exists("/tmp/xtu_cow_dbg"):
                print(f"[xtu-cow] apply req={str(request_id)[-6:]} block_idx={block_idx} "
                      f"src={getattr(src, 'block_id', -1)} dst={getattr(dst, 'block_id', -1)}",
                      flush=True)
        except Exception:      # noqa: BLE001
            pass
    # <<< xtu-d11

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
    applied = "xtu-d11" in src

    if mode == "--check":
        if applied:
            print("✅ D11 已应用")
            return 0
        ok = (src.count(ANCHOR_REG) == 1 and src.count(ANCHOR_COW) == 1
              and src.count(ANCHOR_CALL) == 1)
        print("✅ D11 可应用（三处锚点各 1 次）" if ok
              else f"⛔ 锚点计数 reg={src.count(ANCHOR_REG)} cow={src.count(ANCHOR_COW)} "
                   f"call={src.count(ANCHOR_CALL)}")
        return 0 if ok else 1

    if mode == "--apply":
        if applied:
            print("✅ 已是应用状态")
            return 0
        if (src.count(ANCHOR_REG) != 1 or src.count(ANCHOR_COW) != 1
                or src.count(ANCHOR_CALL) != 1):
            print("⛔ 锚点不唯一，拒绝修改")
            return 1
        out = src.replace(ANCHOR_REG, REG_BLOCK + ANCHOR_REG, 1)
        out = out.replace(ANCHOR_COW, COW_BLOCK + ANCHOR_COW, 1)
        _call_anchor = (
            "        req_blocks[block_idx] = cow_block\n"
            "        self._pending_cow_copies.append((source_block, cow_block))\n"
            "        cow_block.ref_cnt += 1\n"
        )
        out = out.replace(_call_anchor, _call_anchor + CALL_LINE, 1)
        p.write_text(out)
        print("✅ D11 已应用（注册点 + 辅助方法 + apply 调用点）")
        return 0

    if not applied:
        print("✅ 未应用，无需回退")
        return 0
    out = src.replace(REG_BLOCK, "", 1).replace(COW_BLOCK, "", 1).replace(CALL_LINE, "", 1)
    p.write_text(out)
    print("✅ D11 已回退")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
