# SPDX-License-Identifier: Apache-2.0
"""D16：在 **ds41f 自己的** `prepare_attn` 里打印 `slot_mappings` 的峰值。

## 为什么需要它

`gpu_model_runner._get_slot_mapping` 不在 ds41f 的实际路径上（台账 #358 实测两轮 0 行），
ds41f 走 `models/deepseek_v41/nvidia/model_state.py::prepare_attn`，slot 以
`[num_groups, num_tokens]` 张量传入。这里直接量它的**每组建模最大值**。

触发文件：`/tmp/xtu_d16_dbg`
"""

import sys
from pathlib import Path

REL = "vllm/models/deepseek_v41/nvidia/model_state.py"
ANCHOR = """        if self._replay is None:
            specs = [group.kv_cache_spec for group in kv_cache_config.kv_cache_groups]
"""

BLOCK = '''        # >>> xtu-d16 (诊断 2026-11-12)：slot_mappings 峰值（ds41f 自己的路径）
        try:
            import os as _d16_os
            if _d16_os.path.exists("/tmp/xtu_d16_dbg"):
                _sm = slot_mappings
                _parts = []
                if hasattr(_sm, "dim") and _sm.dim() == 2:
                    for _g in range(_sm.shape[0]):
                        _row = _sm[_g]
                        _parts.append(f"g{_g}:{int(_row.max())}")
                else:
                    _parts.append(f"flat:{int(_sm.max())}")
                print("[xtu-d16] " + " ".join(_parts) +
                      f" tokens={int(_sm.shape[-1])}", flush=True)
        except Exception:      # noqa: BLE001
            pass
        # <<< xtu-d16
'''


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in ("--check", "--apply", "--revert"):
        print(__doc__)
        return 2
    mode, root = sys.argv[1], Path(sys.argv[2])
    p = root / REL
    src = p.read_text()
    applied = "xtu-d16" in src
    if mode == "--check":
        if applied:
            print("✅ D16 已应用")
            return 0
        ok = src.count(ANCHOR) == 1
        print("✅ D16 可应用（锚点 1 次）" if ok else f"⛔ 锚点 {src.count(ANCHOR)} 次")
        return 0 if ok else 1
    if mode == "--apply":
        if applied:
            print("✅ 已是应用状态")
            return 0
        if src.count(ANCHOR) != 1:
            print("⛔ 锚点不唯一")
            return 1
        p.write_text(src.replace(ANCHOR, BLOCK + ANCHOR, 1))
        print("✅ D16 已应用")
        return 0
    if not applied:
        print("✅ 未应用")
        return 0
    p.write_text(src.replace(BLOCK, "", 1))
    print("✅ D16 已回退")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
