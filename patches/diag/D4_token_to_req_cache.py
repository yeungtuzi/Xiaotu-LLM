# SPDX-License-Identifier: Apache-2.0
"""D4：修正 `token_to_req_indices` 的“复用旧映射”缺陷（2026-11-11）。

## 缺陷（上游代码，`vllm/v1/attention/backend.py:495-522`）

```python
if self._token_to_req_indices_cache is not None:
    return self._token_to_req_indices_cache[:num_tokens]   # 不重算
```

而 `vllm/v1/worker/gpu/attn_utils.py:518/555` 会把**本组算出的映射传给下一组**：

```python
_token_to_req_indices_cache=token_to_req_indices,
...
token_to_req_indices = common_attn_metadata._token_to_req_indices_cache
```

各组（本树有 4 个 KV 组：gid0/1/2 各 11 层 + SWA 组）的 padding / 分块边界**可以不同**，
一旦不同，后一组就拿着前一组的“token→请求”映射去算 ⇒

* 轻：注意力/验证把 token 算到别的请求上 ⇒ **不报错，只出错答案**；
* 重：越界访问 ⇒ `CUDA error: an illegal memory access`（2026-11-11 14:26 实测到，引擎直接死）。

## 修法（最小改动）

给缓存**按布局设键** `(num_actual_tokens, query_start_loc_cpu[-1], num_reqs)`：
布局相同则复用（保留原优化），布局不同必须重算。

## 用法

```bash
python3 D4_token_to_req_cache.py --check  <vllm 树根>   # 只检查是否已应用/是否可应用
python3 D4_token_to_req_cache.py --apply  <vllm 树根>
python3 D4_token_to_req_cache.py --revert <vllm 树根>
```
"""

import sys
from pathlib import Path

REL = "vllm/v1/attention/backend.py"

OLD_CHECK = """        if self._token_to_req_indices_cache is not None:
            assert self._token_to_req_indices_cache.device == buffer.device
            assert self._token_to_req_indices_cache.dtype == torch.int32
            assert self._token_to_req_indices_cache.shape[0] >= num_tokens
            return self._token_to_req_indices_cache[:num_tokens]
"""

NEW_CHECK = """        # ⛔ [D4 2026-11-11] 缓存必须按“布局”设键：`attn_utils` 会把本组算出的映射
        #    传给下一个 attn group，而各组的 padding/分块边界可以不同（本树有 4 个 KV 组）
        #    ⇒ 复用同一映射会错位：轻则把 token 算到别的请求上（不报错、只出错答案），
        #    重则越界 ⇒ `CUDA error: an illegal memory access`（已实测打挂引擎）。
        _d4_key = (int(self.num_actual_tokens), int(self.query_start_loc_cpu[-1]),
                   int(self.query_start_loc.shape[0]) - 1)
        if (self._token_to_req_indices_cache is not None
                and getattr(self, "_token_to_req_indices_key", None) == _d4_key):
            assert self._token_to_req_indices_cache.device == buffer.device
            assert self._token_to_req_indices_cache.dtype == torch.int32
            assert self._token_to_req_indices_cache.shape[0] >= num_tokens
            return self._token_to_req_indices_cache[:num_tokens]
"""

OLD_ASSIGN = """        self._token_to_req_indices_cache = buffer[:num_output_tokens]
        return self._token_to_req_indices_cache[:num_tokens]
"""

NEW_ASSIGN = """        self._token_to_req_indices_cache = buffer[:num_output_tokens]
        self._token_to_req_indices_key = _d4_key     # [D4] 记录本映射对应的布局
        return self._token_to_req_indices_cache[:num_tokens]
"""


def _count(text: str, needle: str) -> int:
    return text.count(needle)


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

    applied = "D4 2026-11-11" in src or "_token_to_req_indices_key" in src
    if mode == "--check":
        if applied:
            print("✅ D4 已应用")
            return 0
        ok = _count(src, OLD_CHECK) == 1 and _count(src, OLD_ASSIGN) == 1
        print("✅ D4 可应用（两处锚点各命中 1 次）" if ok
              else f"⛔ D4 锚点不唯一：check={_count(src, OLD_CHECK)} assign={_count(src, OLD_ASSIGN)}")
        return 0 if ok else 1

    if mode == "--apply":
        if applied:
            print("✅ 已是应用状态，无事可做")
            return 0
        if _count(src, OLD_CHECK) != 1 or _count(src, OLD_ASSIGN) != 1:
            print("⛔ 锚点不唯一，拒绝修改")
            return 1
        out = src.replace(OLD_CHECK, NEW_CHECK, 1).replace(OLD_ASSIGN, NEW_ASSIGN, 1)
        p.write_text(out)
        print("✅ D4 已应用")
        return 0

    # --revert
    if not applied:
        print("✅ 未应用，无需回退")
        return 0
    out = src.replace(NEW_CHECK, OLD_CHECK, 1).replace(NEW_ASSIGN, OLD_ASSIGN, 1)
    p.write_text(out)
    print("✅ D4 已回退")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
