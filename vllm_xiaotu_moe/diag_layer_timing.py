# SPDX-License-Identifier: Apache-2.0
"""逐子模块 GPU 时间归因（**纯诊断，默认关闭**）。

## 为什么需要它

2026-11-13 的实测（`dev-docs/HANDOFF_QFN_1500TOKS_2026-11-13.md`）把 15K prefill 的
46.6 s 拆成了：MoE 全流程 `lgpu` **3.12 s（6.7%）**，其余 **约 43 s 落在 `bounds`**
（层入口 `seg_start.cpu()` 的设备同步）上。逐层对齐采样证明那段时间
**GPU 计算单元 100% 忙、功耗与正常层同级** ⇒ 是真内核在执行，不是主机停顿、也不是等 DMA。

正常层 `total ≈ 82–91 ms`（`bounds ≈ 22 ms` + `loop ≈ 62 ms`），停顿层达 **0.46–8.7 s**，
且停顿位置**每次请求都不同**（数据相关）。把停顿消掉 ⇒ `48 × 90 ms ≈ 4.3 s` ⇒ 约 **3700 tok/s**。
⇒ 定位这 43 s 落在层内哪个环节，是当前唯一的关键路径。

`torch.profiler` 在 MUSA 上**拿不到 kernel 时间**（`ProfilerActivity.CUDA` 被禁用，
`device_time_total` 恒 0；2026-11-13 复测确认 §9.98 的结论），所以只能自己埋 event。

## 做法（零侵入，只在 `XIAOTU_QLAYER=1` 时生效）

`Qwen4ExpDecoderLayer.forward` 的算子序列是：
`PLE(仅个别层) → attn_hc.mix/combine_and_mix → linear_attn | self_attn(QSA)
 → mlp_hc.combine_and_mix → mlp(MoE)`

本模块在 `load_weights` 之后：
1. 把 **层类的 `forward`** 包一层，记 `total`（层总时间）——这一处保证每层都会触发；
2. 给每层的注意力模块（`linear_attn` 或 `self_attn`）挂 `forward_pre_hook`+`forward_hook`，记 `attn`。

⛔ **不要**给 `attn_hyper_connection` / `mlp_hyper_connection` 挂 forward hook：
decoder 里调用的是 `attn_hc.combine_and_mix(...)` 这类**方法**，不经 `__call__`
⇒ forward hook 永不触发（2026-11-13 踩过：整轮 `[qlt]` 一行都没打印 ✗）。
HC 的耗时因此用 `rest = total - attn` 反推。

在**下一层入口**结算（那一刻上一层的 MoE 已做过整设备同步，事件必然完成），逐层打印：

```
[qlt] L07 type=linear_attention total=  93.2 attn= 22.4 rest= 70.8 (ms)
```

判据：
* `attn` 列与 `total` 同步放大 ⇒ 抖动在**注意力**（QSA 稀疏 gather / GatedDeltaNet chunked scan）；
* `attn` 稳定而 `rest` 放大 ⇒ 抖动在 **hyperconnection 或 MoE 路由器**；
* 两者都不动而层总时间仍大 ⇒ 抖动在层外（模型头部/尾部）。

⚠️ event 有 ~µs 级开销、且不改变执行语义 ⇒ 数值可用，但**不要用本模式跑基准**。
"""
from __future__ import annotations

import os
import time

_ST = {
    "dattn": {},
    "dlyr": {},
    "dlyrm": {},
    "dpost": {},
    "hax": {},
    "installed": False,
    "cls_patched": False,
    "hc_patched": False,
    "attached": False,
    "pend": [],
    "rows": {},
    "cur": None,
    "n_layers": 0,
}


def _enabled() -> bool:
    return os.environ.get("XIAOTU_QLAYER", "0") == "1"


def _event(torch):
    try:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e
    except Exception:      # noqa: BLE001
        return None


def _flush(idx) -> None:
    if idx is None:
        return
    row = _ST["rows"].pop(idx, None)
    if not row:
        return
    att = row.get("attn", 0.0)
    a = row.get("hcA", 0.0)
    m = row.get("hcM", 0.0)
    g = row.get("mlp", 0.0)
    # ⭐【XIAOTU_QLT_SYNC=1】`dattn` = 注意力返回后**立即设备同步**的墙钟。
    #   与 `attn`（同流 event 对，可被后续工作"吸收"）构成正负对照：
    #   这份时间**无处可躲**，是注意力真实设备代价的上界（含同步固定开销）。
    d = _ST["dattn"].pop(idx, -1.0)
    dl = _ST["dlyr"].pop(idx, -1.0)
    dm = _ST["dlyrm"].pop(idx, -1.0)
    dp = _ST["dpost"].pop(idx, -1.0)
    print("[qlt] L%02d type=%-16s dlyr=%9.1f dlyr_m=%9.1f dpost=%9.1f "
          "attn=%8.1f dattn=%9.1f hcA=%8.1f hcM=%8.1f mlp=%9.1f (ms)"
          % (idx, row.get("_type", "?"), dl, dm, dp, att, d, a, m, g), flush=True)


def _resolve(torch, new_idx) -> None:
    """把已完成的事件对结算进 `_ST["rows"]`；层号切换时打印上一层。"""
    keep = []
    for idx, name, e0, e1 in _ST["pend"]:
        try:
            done = bool(e1.query())
        except Exception:      # noqa: BLE001
            done = False
        if not done:
            keep.append((idx, name, e0, e1))
            continue
        try:
            ms = float(e0.elapsed_time(e1))
        except Exception:      # noqa: BLE001
            ms = 0.0
        slot = _ST["rows"].setdefault(idx, {})
        slot[name] = slot.get(name, 0.0) + ms
    _ST["pend"] = keep

    if new_idx is not None and _ST["cur"] is not None and new_idx != _ST["cur"]:
        _flush(_ST["cur"])
    if new_idx is not None:
        _ST["cur"] = new_idx


def _attach(model, torch) -> None:
    layer_cls = None
    layers = []
    for m in model.modules():
        if type(m).__name__ == "Qwen4ExpDecoderLayer":
            layer_cls = type(m)
            layers.append(m)
    if layer_cls is None or not layers:
        print("[xtu-qlayer] 未找到 Qwen4ExpDecoderLayer ⇒ 跳过", flush=True)
        return

    # ---- 1) 层类 forward：记 total + 驱动结算/打印（保证每层必触发）----
    if not _ST["cls_patched"]:
        orig = layer_cls.forward

        def forward(self, *a, **kw):      # noqa: ANN001
            try:
                idx = int(getattr(self, "layer_idx", -1))
            except Exception:      # noqa: BLE001
                idx = -1
            _resolve(torch, idx if idx >= 0 else None)
            if idx < 0:
                return orig(self, *a, **kw)
            slot = _ST["rows"].setdefault(idx, {})
            slot.setdefault("_type", str(getattr(self, "layer_type", "?")))
            # ⭐【XIAOTU_QLT_SYNC=1】层 forward **入口**的设备级同步。
            #   与 `dattn`（注意力出口）、`bounds`（MoE 入口、只看主流）三点合起来，
            #   就能把一层的时间切开：
            #     dlyr  →  dattn  →  bounds
            #   * `dlyr` 大 ⇒ **上一层遗留**（`lgpu` 的设备级同步没真正清空）；
            #   * `dlyr` 小、`dattn` 大 ⇒ 时间在**层入口到注意力出口**之间（PLE / HC）；
            #   * 两者都小 ⇒ 时间在**注意力出口到 `bounds`** 之间。
            if os.environ.get("XIAOTU_QLT_SYNC", "0") == "1":
                try:
                    # ⭐ 先只同步**当前（主流）**：`dlyr_m` 大 ⇒ 积压在主流（内核排队）；
                    #   `dlyr_m` 小、`dlyr` 大 ⇒ 积压在**别的流**（DMA 预取流 / 侧流）。
                    _ts = time.perf_counter()
                    torch.musa.current_stream().synchronize()
                    _ST["dlyrm"][idx] = (time.perf_counter() - _ts) * 1e3
                except Exception:      # noqa: BLE001
                    pass
                try:
                    _ts = time.perf_counter()
                    torch.musa.synchronize()
                    _ST["dlyr"][idx] = (time.perf_counter() - _ts) * 1e3
                except Exception:      # noqa: BLE001
                    pass
            _hx_on = os.environ.get("XIAOTU_QLT_HOSTAXIS", "0") == "1"
            if _hx_on:
                _ST["hax"][idx] = [("entry", time.perf_counter())]
            e0 = _event(torch)
            out = orig(self, *a, **kw)
            e1 = _event(torch)
            if _hx_on:
                _ax = _ST["hax"].get(idx) or []
                _ax.append(("exit", time.perf_counter()))
                if len(_ax) >= 3:
                    _p = [_ax[0][1]]
                    _segs = []
                    for _nm, _tc in _ax[1:]:
                        _segs.append("%s=%.1f" % (_nm, (_tc - _p[-1]) * 1e3))
                        _p.append(_tc)
                    _tot = (_ax[-1][1] - _ax[0][1]) * 1e3
                    print("[hax] L%02d total=%8.1fms  %s"
                          % (idx, _tot, "  ".join(_segs)), flush=True)
                _ST["hax"].pop(idx, None)
            if e0 is not None and e1 is not None:
                _ST["pend"].append((idx, "total", e0, e1))
            return out

        layer_cls.forward = forward
        _ST["cls_patched"] = True

    # ---- 2) 注意力模块：模块级 hook（`self.linear_attn(...)` 会走 __call__ ✓）----
    n = 0
    for m in layers:
        try:
            idx = int(getattr(m, "layer_idx", -1))
        except Exception:      # noqa: BLE001
            idx = -1
        if idx < 0:
            continue
        att = getattr(m, "linear_attn", None) or getattr(m, "self_attn", None)
        if att is not None:
            def _pre(mod, args, _idx=idx):      # noqa: ANN001
                mod._xtu_e0 = _event(torch)
                return None

            def _post(mod, args, out, _idx=idx):  # noqa: ANN001
                e0 = getattr(mod, "_xtu_e0", None)
                e1 = _event(torch)
                # ⭐【XIAOTU_QLT_SYNC=1】注意力一返回就**立即设备同步**，
                #   把这份代价钉死，不给后续工作"吸收"的机会（诊断专用，默认关）。
                if os.environ.get("XIAOTU_QLT_HOSTAXIS", "0") == "1":
                    _ax = _ST["hax"].get(_idx)
                    if _ax is not None:
                        _ax.append(("attn", time.perf_counter()))
                if os.environ.get("XIAOTU_QLT_SYNC", "0") == "1":
                    try:
                        _ts = time.perf_counter()
                        torch.musa.synchronize()
                        _ST["dattn"][_idx] = (time.perf_counter() - _ts) * 1e3
                    except Exception:      # noqa: BLE001
                        pass
                if e0 is not None and e1 is not None:
                    _ST["pend"].append((_idx, "attn", e0, e1))
                return None

            att.register_forward_pre_hook(_pre)
            att.register_forward_hook(_post)
            n += 1
        # ⭐ MoE（`self.mlp(...)` 也走 __call__）——这是**关键一环**：
        #    `lgpu` 是 CPU 入队计时（gpu_prefill_fp8.py:2442 `perf_counter`），
        #    MoE 的真实 GPU 时间此前一直没被量到，全被下一层的 `bounds` 同步吸收。
        mlp = getattr(m, "mlp", None)
        if mlp is not None:
            def _pre_m(mod, args, _idx=idx):      # noqa: ANN001
                if os.environ.get("XIAOTU_QLT_HOSTAXIS", "0") == "1":
                    _ax = _ST["hax"].get(_idx)
                    if _ax is not None:
                        _ax.append(("moepre", time.perf_counter()))
                mod._xtu_e0 = _event(torch)
                return None

            def _post_m(mod, args, out, _idx=idx):  # noqa: ANN001
                if os.environ.get("XIAOTU_QLT_HOSTAXIS", "0") == "1":
                    _ax = _ST["hax"].get(_idx)
                    if _ax is not None:
                        _ax.append(("moe", time.perf_counter()))
                e0 = getattr(mod, "_xtu_e0", None)
                e1 = _event(torch)
                # ⭐【XIAOTU_QLT_SYNC=1】MoE **返回后**立即设备级同步（`dpost`）。
                #   `lgpu` 已在 MoE 主循环后同步过一次，所以 `dpost` 只应包含
                #   「`lgpu` → MoE 返回」这一小段的设备工作。
                #   判别：`dpost` 小、下一层 `dlyr` 大 ⇒ 积压产生在 **`mlp_hc`**
                #   （层内最后一步，且它自己的 `hcM` 用的是已被证伪的 event 对，不可信）；
                #   `dpost` 本身就大 ⇒ 积压产生在 **MoE 内部 `lgpu` 之后**。
                if os.environ.get("XIAOTU_QLT_SYNC", "0") == "1":
                    try:
                        _ts = time.perf_counter()
                        torch.musa.synchronize()
                        _ST["dpost"][_idx] = (time.perf_counter() - _ts) * 1e3
                    except Exception:      # noqa: BLE001
                        pass
                if e0 is not None and e1 is not None:
                    _ST["pend"].append((_idx, "mlp", e0, e1))
                return None

            mlp.register_forward_pre_hook(_pre_m)
            mlp.register_forward_hook(_post_m)
        # 给两个 HC 模块打标，供方法级计时区分 attn_hc / mlp_hc
        for attr, tag in (("attn_hyper_connection", "hcA"),
                          ("mlp_hyper_connection", "hcM")):
            hc = getattr(m, attr, None)
            if hc is not None:
                hc._xtu_tag = tag
                hc._xtu_lidx = idx

    # ---- 3) HC 方法级计时 ----
    # ⛔ HC 的 mix/combine_and_mix 是**按方法调用**的，挂 forward hook 永不触发（见模块 docstring），
    #    必须在**类**上包一层方法。
    hc_cls = None
    for m in model.modules():
        if type(m).__name__ == "GatedResidual":
            hc_cls = type(m)
            break
    if hc_cls is not None and not _ST["hc_patched"]:
        for meth in ("mix", "combine_and_mix"):
            orig_m = getattr(hc_cls, meth, None)
            if orig_m is None:
                continue

            def _wrap(orig_m, meth):      # noqa: ANN001
                def method(self, *a, **kw):      # noqa: ANN001
                    tag = getattr(self, "_xtu_tag", None)
                    lidx = getattr(self, "_xtu_lidx", -1)
                    if tag is None or lidx < 0:
                        return orig_m(self, *a, **kw)
                    e0 = _event(torch)
                    out = orig_m(self, *a, **kw)
                    e1 = _event(torch)
                    if e0 is not None and e1 is not None:
                        _ST["pend"].append((lidx, tag, e0, e1))
                    return out

                return method

            setattr(hc_cls, meth, _wrap(orig_m, meth))
        _ST["hc_patched"] = True
        print("[xtu-qlayer] 已包 HC 方法 mix/combine_and_mix（hcA/hcM 计时）", flush=True)

    _ST["n_layers"] = n
    print("[xtu-qlayer] 已挂载 %d 层的 注意力 + HC 方法 + MoE 的 GPU 计时（诊断模式）" % n,
          flush=True)


def install() -> bool:
    """幂等安装；所有开关都关时**完全不改任何行为**。

    ⭐ 本函数同时充作「诊断/调参补丁的统一入口」：先调用同族 installer
    （各自有独立 env 门控，未设就各自立刻返回），再安装本模块的逐层计时。
    这样只需在插件 `__init__.py` 里挂**一处**，后续新增诊断/调参口不必再改 `__init__.py`。
    """
    for _mod, _fn in (("qsa_tuning_musa", "install"),):
        try:
            _m = __import__(f"{__package__}.{_mod}", fromlist=[_fn])
            getattr(_m, _fn)()
        except Exception as exc:      # noqa: BLE001  子 installer 失败绝不影响主线
            print("[xtu-diag] %s.%s 跳过（%s: %s）"
                  % (_mod, _fn, type(exc).__name__, exc), flush=True)

    if not _enabled():
        return False
    if _ST["installed"]:
        return True
    try:
        import torch
        import vllm.models.qwen4_exp.nvidia.model as _qm
    except Exception as exc:      # noqa: BLE001
        print("[xtu-qlayer] 跳过（%s: %s）" % (type(exc).__name__, exc), flush=True)
        return False

    cls = getattr(_qm, "Qwen4ExpForCausalLM", None)
    if cls is None:
        return False
    _orig = cls.load_weights

    def load_weights(self, weights):
        out = _orig(self, weights)
        if not _ST["attached"]:
            _ST["attached"] = True
            try:
                _attach(self, torch)
            except Exception as exc:      # noqa: BLE001
                print("[xtu-qlayer] attach 失败（%s: %s）"
                      % (type(exc).__name__, exc), flush=True)
        return out

    cls.load_weights = load_weights
    cls._xtu_qlayer_patched = True
    _ST["installed"] = True
    print("[xtu-qlayer] 已安装（XIAOTU_QLAYER=1）", flush=True)
    return True
