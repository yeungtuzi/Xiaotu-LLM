#!/usr/bin/env python3
"""`scripts/cmp_logits_diag.py` 的功能自测（退出码 0=通过）。

覆盖：
1. 两侧完全一致 ⇒ exit 0；
2. 第 2 步 hash 差 1.0（超阈值）⇒ exit 1，且报出 call=2；
3. hash 差 0.4（<0.5 阈值）且 amax 相同 ⇒ 视为一致（量化噪声容忍）；
4. amax 不同 ⇒ 即使 hash 很近也必须报分叉；
5. 一侧没有记录 ⇒ exit 2（输入不足）。
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "scripts" / "cmp_logits_diag.py"


def line(call: int, amax: int, amaxv: float, h: float, rows: int = 6) -> str:
    return (
        f"[vllm-xtu-moe/shims] [logits-diag] call={call} rows={rows} "
        f"amax={amax} amaxv={amaxv:.6f} hash={h:.1f}\n"
    )


def run(a_text: str, b_text: str) -> tuple[int, str]:
    with tempfile.TemporaryDirectory() as td:
        pa = Path(td) / "a.log"
        pb = Path(td) / "b.log"
        pa.write_text(a_text, encoding="utf-8")
        pb.write_text(b_text, encoding="utf-8")
        p = subprocess.run(
            [sys.executable, str(TOOL), str(pa), str(pb)],
            capture_output=True, text=True, timeout=60,
        )
        return p.returncode, p.stdout + p.stderr


def main() -> int:
    if not TOOL.is_file():
        print(f"❌ 缺少 {TOOL}")
        return 1
    base = line(1, 1234, 18.25, 999.0) + line(2, 4321, 19.5, 1234.0)

    rc, out = run(base, base)
    if rc != 0 or "全部一致" not in out:
        print(f"❌ 用例1 一致应为 exit 0 且含“全部一致”，实得 rc={rc}\n{out}")
        return 1

    rc, out = run(base, line(1, 1234, 18.25, 999.0) + line(2, 4321, 19.499, 1233.0))
    if rc != 1 or "call=2" not in out:
        print(f"❌ 用例2 应报 call=2 分叉（exit 1），实得 rc={rc}\n{out}")
        return 1

    rc, out = run(base, line(1, 1234, 18.25, 999.0) + line(2, 4321, 19.5, 1233.6))
    if rc != 0:
        print(f"❌ 用例3 hash 差 0.4 应视为一致（exit 0），实得 rc={rc}\n{out}")
        return 1

    rc, out = run(base, line(1, 1234, 18.25, 999.0) + line(2, 9999, 19.5, 1234.0))
    if rc != 1 or "call=2" not in out:
        print(f"❌ 用例4 amax 不同必须报分叉，实得 rc={rc}\n{out}")
        return 1

    rc, out = run(base, "")
    if rc != 2:
        print(f"❌ 用例5 一侧无记录应 exit 2，实得 rc={rc}\n{out}")
        return 1

    print("✅ cmp_logits_diag 5 个用例全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
