#!/usr/bin/env python3
"""`accept_degen.warn_truncated` 的回归测试（退出码 0=通过）。

来由（台账 #589）：`--maxtok 32` 曾把“答案被截断”误判成“答错”，属假阴性，会引导去修
不存在的问题。本测试确保护栏本身**该告警时告警、不该告警时闭嘴**。
"""
from __future__ import annotations

import importlib.util
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "scripts" / "accept_degen.py"


def load_module():
    spec = importlib.util.spec_from_file_location("accept_degen_under_test", MOD)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    assert spec.loader is not None
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def run_case(mod, records: list[dict], maxtok: int) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.warn_truncated(records, "A", maxtok)
    return buf.getvalue()


def main() -> int:
    if not MOD.is_file():
        print(f"❌ 缺少 {MOD}")
        return 1
    mod = load_module()
    if not hasattr(mod, "warn_truncated"):
        print("❌ accept_degen 里没有 warn_truncated（护栏被删了？见台账 #589）")
        return 1

    fails = 0

    # 1) 全部截断且为空 ⇒ 必须告警
    recs = [{"finish": "length", "got_empty": True} for _ in range(10)]
    out = run_case(mod, recs, 32)
    if "maxtok=32" not in out or "无效" not in out:
        print(f"❌ 用例1 截断臂应告警，实得：{out!r}")
        fails += 1

    # 2) 全部正常停止 ⇒ 不得告警
    recs = [{"finish": "stop", "got_empty": False} for _ in range(10)]
    if run_case(mod, recs, 512) != "":
        print("❌ 用例2 正常臂不应告警")
        fails += 1

    # 3) 恰好半数截断（5/10）⇒ 按“≥半数”应当告警
    recs = ([{"finish": "length", "got_empty": True}] * 5
            + [{"finish": "stop", "got_empty": False}] * 5)
    if "无效" not in run_case(mod, recs, 64):
        print("❌ 用例3 半数截断应告警（判据是 ≥半数）")
        fails += 1

    # 4) 少数截断（2/10）⇒ 不告警（避免噪声）
    recs = ([{"finish": "length", "got_empty": True}] * 2
            + [{"finish": "stop", "got_empty": False}] * 8)
    if run_case(mod, recs, 512) != "":
        print("❌ 用例4 少数截断不应告警")
        fails += 1

    # 5) finish=length 但实得不空（答了一半但有数字）⇒ 不告警（那是真答错）
    recs = [{"finish": "length", "got_empty": False} for _ in range(10)]
    if run_case(mod, recs, 32) != "":
        print("❌ 用例5 实得非空时不应按“截断”告警")
        fails += 1

    # 6) 空列表 ⇒ 不崩、不告警
    if run_case(mod, [], 512) != "":
        print("❌ 用例6 空输入不应告警")
        fails += 1

    if fails:
        print(f"❌ {fails} 个用例失败")
        return 1
    print("✅ warn_truncated 6 个用例全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
