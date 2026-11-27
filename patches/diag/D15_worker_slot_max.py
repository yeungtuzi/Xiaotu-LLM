# SPDX-License-Identifier: Apache-2.0
"""D15：打印**本步实际使用**的 slot / block_table 最大值（只读，触发文件 /tmp/xtu_slotmax_dbg）。

## 为什么

台账 #353 里，块哈希表条目数（≈8.5K）与失败同步，但那只是“累计消费量”的**代理**；
真正被 kernel 使用的是 `slot_mapping` 与 `block_table`。这里直接量它们的**最大值**，
看哪一个先越过门槛、以及 0.83 通过档是否被压在阈值以下。
"""

import sys
from pathlib import Path

REL = "vllm/v1/worker/gpu_model_runner.py"

ANCHOR = """        slot_mappings_by_gid = {
            gid: _get_slot_mapping(gid)
            for gid, _ in enumerate(self.kv_cache_config.kv_cache_groups)
        }
"""

BLOCK = '''        # >>> xtu-d15 (诊断 2026-11-12)：本步 slot / block_table 最大值
        try:
            import os as _s_os
            if _s_os.path.exists("/tmp/xtu_slotmax_dbg"):
                _s_parts = []
                for _g, _sm in slot_mappings_by_gid.items():
                    if _sm is None or _sm.numel() == 0:
                        continue
                    _mx = int(_sm.max())
                    _bt = self.input_batch.block_table[_g].block_table.gpu
                    _btmx = int(_bt.max()) if _bt is not None and _bt.numel() else -1
                    _s_parts.append(f"g{_g}:slot={_mx},blk={_btmx}")
                print("[xtu-slotmax] " + " ".join(_s_parts), flush=True)
        except Exception:      # noqa: BLE001
            pass
        # <<< xtu-d15
'''


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in ("--check", "--apply", "--revert"):
        print(__doc__)
        return 2
    mode, root = sys.argv[1], Path(sys.argv[2])
    p = root / REL
    src = p.read_text()
    applied = "xtu-d15" in src
    if mode == "--check":
        if applied:
            print("✅ D15 已应用")
            return 0
        ok = src.count(ANCHOR) == 1
        print("✅ D15 可应用（锚点 1 次）" if ok else f"⛔ 锚点 {src.count(ANCHOR)} 次")
        return 0 if ok else 1
    if mode == "--apply":
        if applied:
            print("✅ 已是应用状态")
            return 0
        if src.count(ANCHOR) != 1:
            print("⛔ 锚点不唯一")
            return 1
        p.write_text(src.replace(ANCHOR, ANCHOR + BLOCK, 1))
        print("✅ D15 已应用")
        return 0
    if not applied:
        print("✅ 未应用")
        return 0
    p.write_text(src.replace(BLOCK, "", 1))
    print("✅ D15 已回退")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
