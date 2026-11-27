# SPDX-License-Identifier: Apache-2.0
"""QSA 稀疏注意力的 kernel 配置覆盖（MUSA 专用调参口，**默认关闭**）。

## 为什么

`vllm/models/qwen4_exp/nvidia/ops/qsa.py` 的 `_select_config()` 用一张
**在 GB300 上调出来的默认表**决定 `(BLOCK_N, num_splits, num_warps)`，
并且只对 `sm_90`(Hopper) 和 `sm_120`(RTX PRO 6000 Blackwell) 有专门分支：

```python
if _is_sm120(): ...
elif _is_sm90(): ...
elif base_programs > 2048:
    BLOCK_N, target_splits, num_warps = (
        (32, 1, 1) if use_prefill_config else (64, 1, 2)   # ← prefill 拿到 num_warps=1
    )
```

MUSA 的 `get_device_capability()` 既不等于 (9,0) 也不等于 (12,0)
（本项目纪要：`has_device_capability(90)` 在 MUSA 上**恒为 False**），
⇒ 长 prefill（`num_rows=15393 × num_kv_heads=1 > 2048`）**必然落进 **
`(BLOCK_N=32, num_splits=1, num_warps=1)` —— 这是整张表里**并行度最低的一档**
（decode 是 2，其余分支是 4）。

这与 2026-11-13 的实测吻合：15K prefill 里 **93% 的时间**是 MoE 之外的
**真实 GPU 计算**（`%GPU` 中位 100%、功耗与正常层同级），
正常层 MoE 之外只要 ~22 ms，而抖动层可达 **0.46–8.7 s**（最高 390×）。

## 用法

```bash
XIAOTU_QSA_CFG="128:1:8"   # BLOCK_N:num_splits:num_warps，只改 prefill 配置
XIAOTU_QSA_CFG_ALL=1       # 连 decode 一起改（默认只改 prefill）
```

不设 `XIAOTU_QSA_CFG` ⇒ `install()` 立刻返回，**行为逐字不变** ✓

## ⚠️ 这是**调参口**，不是结论

只改 kernel 的 tile/warp，不改数学。但不同 config 下 Triton 的归约顺序可能不同，
因此**必须做数值对拍**（同一 prompt 的 logprob / GSM8K）后才允许开默认。
"""
from __future__ import annotations

import os

_ST = {"installed": False, "cfg": None}


def _parse_cfg():
    raw = os.environ.get("XIAOTU_QSA_CFG", "").strip()
    if not raw:
        return None
    try:
        parts = [int(x) for x in raw.replace(":", ",").split(",") if x.strip()]
        if len(parts) != 3:
            raise ValueError("需要 3 个数：BLOCK_N:num_splits:num_warps")
        bn, ns, nw = parts
        if bn <= 0 or ns <= 0 or nw <= 0:
            raise ValueError("三个数都必须 > 0")
        return (bn, ns, nw)
    except Exception as exc:      # noqa: BLE001
        print(f"[xtu-qsa] XIAOTU_QSA_CFG={raw!r} 解析失败（{exc}）⇒ 忽略", flush=True)
        return None


def install() -> bool:
    """幂等安装；没有 `XIAOTU_QSA_CFG` 时**完全不改任何行为**。"""
    if _ST["installed"]:
        return True
    cfg = _parse_cfg()
    if cfg is None:
        return False
    try:
        import vllm.models.qwen4_exp.nvidia.ops.qsa as _q
    except Exception as exc:      # noqa: BLE001
        print("[xtu-qsa] 跳过（%s: %s）" % (type(exc).__name__, exc), flush=True)
        return False

    orig = getattr(_q, "_select_config", None)
    if orig is None:
        print("[xtu-qsa] 找不到 `_select_config` ⇒ 跳过", flush=True)
        return False

    bn, ns, nw = cfg
    all_phases = os.environ.get("XIAOTU_QSA_CFG_ALL", "0") == "1"

    def _select_config(num_rows, num_kv_heads, use_prefill_config,
                       num_columns, is_fp8=False):      # noqa: ANN001
        if not use_prefill_config and not all_phases:
            return orig(num_rows, num_kv_heads, use_prefill_config,
                        num_columns, is_fp8)
        num_tiles = (int(num_columns) + bn - 1) // bn
        num_splits = min(ns, max(1, num_tiles))
        return bn, nw, num_tiles, num_splits

    _q._select_config = _select_config
    _ST["installed"] = True
    _ST["cfg"] = cfg
    print("[xtu-qsa] 已覆盖 `_select_config`：BLOCK_N=%d num_splits=%d num_warps=%d "
          "（仅 prefill=%s）" % (bn, ns, nw, "否" if all_phases else "是"), flush=True)
    return True
