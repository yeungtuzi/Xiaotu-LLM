# SPDX-License-Identifier: Apache-2.0
"""D6：把 SWA（滑窗）KV 组**排除出前缀缓存**（诊断用，2026-11-11）。

## 目的

同参数下已确认：`NO_PREFIX_CACHE=1` ⇒ 9 条 131K 连发 **9/9 全对**；
`NO_PREFIX_CACHE=0` ⇒ 第 8 条退化（#326/#327）。⇒ 缺陷在**前缀缓存路径**里。

本补丁把 `SlidingWindowSpec.prefix_cacheable` 强制为 False（只有 1 行改动），
使 SWA 组不参与前缀缓存哈希/命中，用来判定：

* **9/9 全对** ⇒ 缺陷在 **SWA 组的前缀缓存参与**（block_mask / 命中长度 / 块注册）；
  随后应当修那块逻辑，而不是长期关掉它（目标要求 PC 常开且 decoder-side SWA bounded replay 可靠）。
* **仍第 8 条坏** ⇒ 与 SWA 组无关，回到 3 个 32-块组的命中/注册路径。

## 用法

```bash
python3 D6_swa_not_cacheable.py --check  <vllm 树根>
python3 D6_swa_not_cacheable.py --apply  <vllm 树根>
python3 D6_swa_not_cacheable.py --revert <vllm 树根>
```
"""

import sys
from pathlib import Path

REL = "vllm/v1/kv_cache_interface.py"

# 在 SlidingWindowSpec 类体内插入一个覆写属性（锚点 = 类定义行 + 其后的 docstring 首行）
# 锚点：SlidingWindowSpec 类体内的第一个方法定义（插在它之前更安全，
# 避免把 @property 夹在 dataclass 字段声明之间）
ANCHOR = """    extra_retained_tokens: int = 0

    def max_admission_blocks_per_request("""

BLOCK = '''    # >>> xtu-d6 (诊断 2026-11-11)：把 SWA 组排除出前缀缓存，用于定位退化根因
    @property
    def prefix_cacheable(self) -> bool:
        return False
    # <<< xtu-d6

'''


def find_insert_pos(src: str) -> int | None:
    if src.count(ANCHOR) != 1:
        return None
    return src.find(ANCHOR)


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
    applied = "xtu-d6" in src

    if mode == "--check":
        if applied:
            print("✅ D6 已应用")
            return 0
        ok = src.count(ANCHOR) == 1
        print("✅ D6 可应用（锚点 1 次）" if ok else f"⛔ 锚点不唯一：{src.count(ANCHOR)}")
        return 0 if ok else 1

    if mode == "--apply":
        if applied:
            print("✅ 已是应用状态")
            return 0
        i = find_insert_pos(src)
        if i is None:
            print("⛔ 锚点不唯一，拒绝修改")
            return 1
        p.write_text(src[:i] + BLOCK + src[i:])
        print("✅ D6 已应用")
        return 0

    if not applied:
        print("✅ 未应用，无需回退")
        return 0
    p.write_text(src.replace(BLOCK, "", 1))
    print("✅ D6 已回退")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
