# SPDX-License-Identifier: Apache-2.0
"""D5：在 vLLM 侧插入 `[xtu-ids]` 输入 token id 指纹（临时诊断，2026-11-11）。

## 为什么必须在 vLLM 侧

插件侧四次尝试全部不可达（见台账 #319）：`mixed_experts.apply()` 里
`_layer_ref._xiaotu_input_ids` 在预填路径上为 `None`。

而 `vllm/v1/worker/gpu/model_runner.py` 的 `input_ids = input_batch.input_ids`
是**每条请求真正的输入**，且 `apply_kv_dump.py` 已证明这种“在 vLLM 侧插入”的方式可行。

## 插入点

`vllm/v1/worker/gpu/model_runner.py`，紧接 `        input_ids = input_batch.input_ids`
（模块化 batch 路径），条件：`/tmp/xtu_ids_dbg` 存在、非 dummy_run、`numel>=4000`。

## 用途

同一 prompt 在两个进程（健康 / 退化）里若拿到**不同的 token id 序列**，
则退化源于输入被改写/截断；若完全相同，则差异在计算侧。

## 用法

```bash
python3 D5_ids_dbg.py --check  <vllm 树根>
python3 D5_ids_dbg.py --apply  <vllm 树根>
python3 D5_ids_dbg.py --revert <vllm 树根>
```
"""

import sys
from pathlib import Path

REL = "vllm/v1/worker/gpu/model_runner.py"

ANCHOR = "        input_ids = input_batch.input_ids\n"

BLOCK = '''        # >>> xtu-ids-dbg (临时诊断 2026-11-11；`/tmp/xtu_ids_dbg` 存在时打印输入指纹)
        try:
            import os as _xtu_os
            if (not dummy_run) and _xtu_os.path.exists("/tmp/xtu_ids_dbg") \\
                    and input_ids is not None and int(input_ids.numel()) >= 4000:
                _xtu_n = int(input_ids.numel())
                _xtu_pos = getattr(input_batch, "positions", None)
                _xtu_p0 = int(_xtu_pos[0]) if _xtu_pos is not None else -1
                _xtu_p1 = int(_xtu_pos[_xtu_n - 1]) if _xtu_pos is not None else -1
                print(f"[xtu-ids] n={_xtu_n} pos={_xtu_p0}..{_xtu_p1} "
                      f"sum={int(input_ids.to('cpu').sum())}", flush=True)
        except Exception:      # noqa: BLE001  诊断绝不能影响主流程
            pass
        # <<< xtu-ids-dbg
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
    applied = "xtu-ids-dbg" in src

    if mode == "--check":
        if applied:
            print("✅ D5 已应用")
            return 0
        ok = src.count(ANCHOR) == 1
        print("✅ D5 可应用（锚点 1 次）" if ok else f"⛔ 锚点不唯一：{src.count(ANCHOR)}")
        return 0 if ok else 1

    if mode == "--apply":
        if applied:
            print("✅ 已是应用状态")
            return 0
        if src.count(ANCHOR) != 1:
            print("⛔ 锚点不唯一，拒绝修改")
            return 1
        p.write_text(src.replace(ANCHOR, ANCHOR + BLOCK, 1))
        print("✅ D5 已应用")
        return 0

    if not applied:
        print("✅ 未应用，无需回退")
        return 0
    p.write_text(src.replace(BLOCK, "", 1))
    print("✅ D5 已回退")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
