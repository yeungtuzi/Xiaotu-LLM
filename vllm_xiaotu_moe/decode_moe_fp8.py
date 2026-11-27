"""Decode 专用 FP8 MoE 内核(pair 中心,M=1)。

为什么单独写(2026-10-19):
  * `gpu_prefill_fp8.gpu_moe_layer_fp8` 是**prefill 内核**:grid=(E, 2I/bn),每个 (expert, 列块) 一个 block,
    且 tile 按大 M 设计。decode 时 M=1、活跃专家 ~10 ⇒ ① 512×12 个 block 绝大多数空转;
    ② 64 行 tile 只用了 1 行 ⇒ 算力空转 ~64×。实测 40 pairs 要 0.9 ms/层,而理论只要 ~12 µs。
  * 本模块把 grid 改为 **P = T×K(≤40)**:一个 block 负责一个 (token, expert) 对的完整 gemv,
    M=1、逐 128 列/行块向量化 ⇒ 发射数与活跃 pair 成正比,不再随 E 放大。

数值口径与 prefill 完全一致:e4m3 单字节 + **fp32 block-128** 尺度;
gate 在 `[0, I)`、up 在 `[I, 2I)`(与 `gpu_prefill_fp8` 的布局同源)。
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from vllm_xiaotu_moe.gpu_prefill_fp8 import _e4m3_uint8_to_f32

# ⛔ 确定性开关必须在**导入期**求值一次:
#   vLLM 会重建 worker 进程的环境，`XIAOTU_DECODE_DET` 这类新名字**不保证传得进来**
#   （实测：服务启动后 Triton 缓存里没有新内核 ⇒ 环境变量未生效）。
#   ⇒ 增加**文件**判据 `/tmp/xiaotu_decode_det`：文件存在即启用，与 env 任一成立即可。
#   两者都在导入期读一次 ⇒ 每次 decode 调用零额外开销。
import os as _os_det

_DET_FILE = "/tmp/xiaotu_decode_det"
USE_DET = (_os_det.environ.get("XIAOTU_DECODE_DET", "0") == "1"
           or _os_det.path.exists(_DET_FILE))


@triton.jit
def _gate_up_pairs_kernel(
    x_ptr, x_ld, ids_ptr, wts_ptr,
    w13_ptr, s13_ptr, acc_ptr,
    P, K, HS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
    W13_E, S13_E,  # ⛔ 第6轮B1：两者都是 .stride(0) 派生 ⇒ 降级为运行时标量
    BH: tl.constexpr, BJ: tl.constexpr, LIMIT: tl.constexpr,
):
    p = tl.program_id(0)
    jb = tl.program_id(1)
    hs = tl.program_id(2)
    e = tl.load(ids_ptr + p)
    if e < 0:
        return
    t = p // K
    HCH: tl.constexpr = H // HS
    h_lo = hs * HCH
    if True:
        j0 = jb * BJ
        j = j0 + tl.arange(0, BJ)
        acc_g = tl.zeros((BJ,), dtype=tl.float32)
        acc_u = tl.zeros((BJ,), dtype=tl.float32)
        for h0 in range(h_lo, h_lo + HCH, BH):
            h = h0 + tl.arange(0, BH)
            x = tl.load(x_ptr + t * x_ld + h).to(tl.float32)
            hb = h0 // 128
            jb = j0 // 128
            # gate: w13[e, h, j];up: w13[e, h, I + j]
            wg = tl.load(w13_ptr + e * W13_E + h[:, None] * (2 * I) + j[None, :])
            wu = tl.load(w13_ptr + e * W13_E + h[:, None] * (2 * I) + (I + j)[None, :])
            sg = tl.load(s13_ptr + e * S13_E + hb * (2 * I // 128) + jb).to(tl.float32)
            su = tl.load(s13_ptr + e * S13_E + hb * (2 * I // 128) + (I // 128 + jb)).to(tl.float32)
            gw = _e4m3_uint8_to_f32(wg) * sg
            uw = _e4m3_uint8_to_f32(wu) * su
            acc_g += tl.sum(x[:, None] * gw, axis=0)
            acc_u += tl.sum(x[:, None] * uw, axis=0)
        tl.atomic_add(acc_ptr + p * (2 * I) + j, acc_g)
        tl.atomic_add(acc_ptr + p * (2 * I) + I + j, acc_u)


@triton.jit
def _act_pairs_kernel(acc_ptr, act_ptr, P, I: tl.constexpr,
                      BI: tl.constexpr, LIMIT: tl.constexpr):
    p = tl.program_id(0)
    ib = tl.program_id(1)
    i = ib * BI + tl.arange(0, BI)
    g = tl.load(acc_ptr + p * (2 * I) + i)
    u = tl.load(acc_ptr + p * (2 * I) + I + i)
    if LIMIT > 0.0:
        g = tl.minimum(g, LIMIT)
        u = tl.minimum(tl.maximum(u, -LIMIT), LIMIT)
    a = (g / (1.0 + tl.exp(-g))) * u
    tl.store(act_ptr + p * I + i, a)


@triton.jit
def _down_pairs_kernel(
    act_ptr, ids_ptr, wts_ptr, w2_ptr, s2_ptr, out_ptr,
    out_ld, P, K, H: tl.constexpr, I: tl.constexpr,
    W2_E, S2_E,  # ⛔ 第6轮B1：两者都是 .stride(0) 派生 ⇒ 降级为运行时标量
    BH: tl.constexpr, BI: tl.constexpr,
):
    p = tl.program_id(0)
    e = tl.load(ids_ptr + p)
    if e < 0:
        return
    t = p // K
    w = tl.load(wts_ptr + p).to(tl.float32)
    act_off = p * I
    h0 = tl.program_id(1) * BH
    i0 = tl.program_id(2) * BI
    if True:
        h = h0 + tl.arange(0, BH)
        i = i0 + tl.arange(0, BI)
        a = tl.load(act_ptr + act_off + i).to(tl.float32)
        wb = tl.load(w2_ptr + e * W2_E + i[:, None] * H + h[None, :])
        sc = tl.load(s2_ptr + e * S2_E + (i0 // 128) * (H // 128) + (h0 // 128)).to(tl.float32)
        acc = tl.sum(a[:, None] * (_e4m3_uint8_to_f32(wb) * sc), axis=0)
        tl.atomic_add(out_ptr + t * out_ld + h, acc * w)


def gpu_moe_decode_fp8(x, topk_ids, topk_weights, w13t, s13t, w2t, s2t,
                       H: int, I: int, K: int, *, device,
                       swiglu_limit: float = 0.0,
                       BH: int = 128, BJ: int = 128, BI: int = 128):
    """decode 版:grid=P=T×K。返回 fp32 [T,H]。"""
    T = int(x.shape[0])
    # ⛔ [xtu 2026-11-01 第三方审计] 内核里的尺度索引把分组宽**硬编码成 128**
    #    （`//128`），而这些 load/store（末条还是 `tl.atomic_add`）**没有 mask**。
    #    BH/BJ/BI 是形参、调用方本可传别的值 ⇒ 一旦 ≠128 或 H/I 不能被 128 整除，
    #    就会**静默错尺度 / 越界写**。这里把不变量钉死，宁可快速失败。
    assert BH == BJ == BI == 128, (
        f"decode_moe_fp8 内核把分组宽硬编码为 128：实际 BH={BH} BJ={BJ} BI={BI}"
    )
    assert H % BH == 0 and I % BJ == 0 and I % BI == 0, (
        f"分组宽必须整除: H={H}%{BH}, I={I}%{BJ}, I={I}%{BI}"
    )
    # ⛔ [同审计] 权重必须显式 `view(torch.uint8)`：若直接传 float8_e4m3fn，
    #    Triton 会推断 fp8e4nv 指针类型 ⇒ SM80/MUSA 编译失败
    #    （对比 gpu_prefill_fp8.py 的显式 view）。
    # ⛔ [xtu 2026-11-01 第三方审计 F8] 原来只白名单 `float8_e4m3fn`（OCP）。若权重是
    #    `float8_e4m3fnuz`（gfx942 归一化后）或其它 1 字节 fp8，指针仍是 fp8 类型，
    #    而内核里 `_e4m3_uint8_to_f32(x)` 的 `x.to(tl.int32)` 是**数值转换**而非位重解释
    #    ⇒ 静默垃圾数。改为：任何非 uint8 的 1 字节类型一律按位重解释成 uint8。
    for _n in ("w13t", "w2t"):
        _t = locals()[_n]
        if _t.dtype != torch.uint8 and _t.element_size() == 1:
            if _n == "w13t":
                w13t = _t.view(torch.uint8)
            else:
                w2t = _t.view(torch.uint8)
    if s13t.dtype == torch.uint8:
        s13t = s13t.view(torch.float32)
    if s2t.dtype == torch.uint8:
        s2t = s2t.view(torch.float32)
    ids = topk_ids.to(torch.int32).reshape(-1)
    wts = topk_weights.to(torch.float32).reshape(-1)
    P = int(ids.numel())
    out = torch.zeros((T, H), dtype=torch.float32, device=device)
    if P == 0:
        return out
    acc = torch.zeros((P, 2 * I), dtype=torch.float32, device=device)
    act = torch.empty((P, I), dtype=torch.float32, device=device)
    HS = 4 if H % (4 * BH) == 0 else 1
    if USE_DET:
        # 确定性路径：按槽写入 + 固定顺序归约（详见文件末尾注释）
        SL = P * 2 * I
        acc_s = torch.zeros((HS * SL,), dtype=torch.float32, device=device)
        _gate_up_pairs_slot_kernel[(P, (I + BJ - 1) // BJ, HS)](
            x, int(x.stride(0)), ids, wts,
            w13t, s13t, acc_s, SL,
            P, K, HS=HS, H=H, I=I,
            W13_E=int(w13t.stride(0)), S13_E=int(s13t.stride(0)),
            BH=BH, BJ=BJ, LIMIT=float(swiglu_limit),
            num_warps=4,
        )
        _act_pairs_sum_kernel[(P, (I + BI - 1) // BI)](
            acc_s, act, SL, P, HS=HS, I=I, BI=BI,
            LIMIT=float(swiglu_limit), num_warps=4)
        slot_ld = T * H
        dslot = torch.zeros((K * slot_ld,), dtype=torch.float32, device=device)
        _down_pairs_slot_kernel[(P, (H + BH - 1) // BH)](
            act, ids, wts, w2t, s2t, dslot, slot_ld,
            int(out.stride(0)), P, K, H=H, I=I,
            W2_E=int(w2t.stride(0)), S2_E=int(s2t.stride(0)),
            BH=BH, BI=BI, num_warps=8,
        )
        _reduce_ranks_kernel[(T, (H + BH - 1) // BH)](
            dslot, out, slot_ld, int(out.stride(0)), K,
            H=H, BH=BH, num_warps=4)
        return out
    _gate_up_pairs_kernel[(P, (I + BJ - 1) // BJ, HS)](
        x, int(x.stride(0)), ids, wts,
        w13t, s13t, acc,
        P, K, HS=HS, H=H, I=I,
        W13_E=int(w13t.stride(0)), S13_E=int(s13t.stride(0)),
        BH=BH, BJ=BJ, LIMIT=float(swiglu_limit),
        num_warps=4,
    )
    _act_pairs_kernel[(P, (I + BI - 1) // BI)](
        acc, act, P, I=I, BI=BI, LIMIT=float(swiglu_limit), num_warps=4)
    _down_pairs_kernel[(P, (H + BH - 1) // BH, (I + BI - 1) // BI)](
        act, ids, wts, w2t, s2t, out,
        int(out.stride(0)), P, K, H=H, I=I,
        W2_E=int(w2t.stride(0)), S2_E=int(s2t.stride(0)),
        BH=BH, BI=BI, num_warps=8,
    )
    return out


# ============================================================================
# 确定性路径（`XIAOTU_DECODE_DET=1` 启用；默认关闭 ⇒ 生产行为逐字不变）
#
# 来由（2026-11-06 实测）：上面三个内核里的 `tl.atomic_add` 让**同一行** `acc[p,:]`
# 与 `out[t,:]` 被多个程序（HS 个 h 分块；K 个 rank × I/BI 个 i 分块）**以不确定顺序**
# 累加 fp32 ⇒ 同一条 prompt 在 `temperature=0` 下会给出不同输出。
# 实测：fresh 进程、`seed=42`、10 次 → **3 种不同的 tool_call 参数**
# （`List current directory contents` / `List directory contents` / `list directory content`）。
#
# 修法：把"原子累加"换成"**按槽写入 + 固定顺序归约**"：
#   ① gate/up：按 `hs` 分槽（HS ≤ 4），`_act_pairs_sum` 按 hs=0..HS-1 顺序求和；
#   ② down   ：grid 去掉 i 分块（改为程序内按 i0 顺序循环），按 `rank` 分槽；
#   ③ 最后 `_reduce_ranks` 按 rank=0..K-1 顺序求和。
# 全程无原子、无竞争 ⇒ 位级可复现。fp32 加法顺序改变会带来 ~1e-7 相对差异，
# 这是"确定性"的必要代价，且远小于 bf16 输出精度。
# ============================================================================


@triton.jit
def _gate_up_pairs_slot_kernel(
    x_ptr, x_ld, ids_ptr, wts_ptr,
    w13_ptr, s13_ptr, acc_ptr, SL_P,
    P, K, HS: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
    W13_E, S13_E,
    BH: tl.constexpr, BJ: tl.constexpr, LIMIT: tl.constexpr,
):
    p = tl.program_id(0)
    jb = tl.program_id(1)
    hs = tl.program_id(2)
    e = tl.load(ids_ptr + p)
    base = hs * SL_P + p * (2 * I)
    if e < 0:
        # 无效 pair：槽必须清零，否则归约会把上一次的残值加进来
        j = jb * BJ + tl.arange(0, BJ)
        tl.store(acc_ptr + base + j, tl.zeros((BJ,), dtype=tl.float32))
        tl.store(acc_ptr + base + I + j, tl.zeros((BJ,), dtype=tl.float32))
        return
    t = p // K
    HCH: tl.constexpr = H // HS
    h_lo = hs * HCH
    if True:
        j0 = jb * BJ
        j = j0 + tl.arange(0, BJ)
        acc_g = tl.zeros((BJ,), dtype=tl.float32)
        acc_u = tl.zeros((BJ,), dtype=tl.float32)
        for h0 in range(h_lo, h_lo + HCH, BH):
            h = h0 + tl.arange(0, BH)
            x = tl.load(x_ptr + t * x_ld + h).to(tl.float32)
            hb = h0 // 128
            jbh = j0 // 128
            wg = tl.load(w13_ptr + e * W13_E + h[:, None] * (2 * I) + j[None, :])
            wu = tl.load(w13_ptr + e * W13_E + h[:, None] * (2 * I) + (I + j)[None, :])
            sg = tl.load(s13_ptr + e * S13_E + hb * (2 * I // 128) + jbh).to(tl.float32)
            su = tl.load(s13_ptr + e * S13_E + hb * (2 * I // 128) + (I // 128 + jbh)).to(tl.float32)
            gw = _e4m3_uint8_to_f32(wg) * sg
            uw = _e4m3_uint8_to_f32(wu) * su
            acc_g += tl.sum(x[:, None] * gw, axis=0)
            acc_u += tl.sum(x[:, None] * uw, axis=0)
        tl.store(acc_ptr + base + j, acc_g)
        tl.store(acc_ptr + base + I + j, acc_u)


@triton.jit
def _act_pairs_sum_kernel(acc_ptr, act_ptr, SL_P, P, HS: tl.constexpr,
                          I: tl.constexpr, BI: tl.constexpr, LIMIT: tl.constexpr):
    p = tl.program_id(0)
    ib = tl.program_id(1)
    i = ib * BI + tl.arange(0, BI)
    g = tl.zeros((BI,), dtype=tl.float32)
    u = tl.zeros((BI,), dtype=tl.float32)
    for s in range(HS):                       # 固定顺序
        base = s * SL_P + p * (2 * I)
        g += tl.load(acc_ptr + base + i)
        u += tl.load(acc_ptr + base + I + i)
    if LIMIT > 0.0:
        g = tl.minimum(g, LIMIT)
        u = tl.minimum(tl.maximum(u, -LIMIT), LIMIT)
    a = (g / (1.0 + tl.exp(-g))) * u
    tl.store(act_ptr + p * I + i, a)


@triton.jit
def _down_pairs_slot_kernel(
    act_ptr, ids_ptr, wts_ptr, w2_ptr, s2_ptr, slot_ptr, slot_ld,
    out_ld, P, K, H: tl.constexpr, I: tl.constexpr,
    W2_E, S2_E,
    BH: tl.constexpr, BI: tl.constexpr,
):
    p = tl.program_id(0)
    e = tl.load(ids_ptr + p)
    t = p // K
    r = p % K
    h0 = tl.program_id(1) * BH
    h = h0 + tl.arange(0, BH)
    if e < 0:
        tl.store(slot_ptr + r * slot_ld + t * out_ld + h, tl.zeros((BH,), dtype=tl.float32))
        return
    w = tl.load(wts_ptr + p).to(tl.float32)
    acc = tl.zeros((BH,), dtype=tl.float32)
    for i0 in range(0, I, BI):                # 程序内按 i0 顺序循环（去掉 i 分块竞争）
        i = i0 + tl.arange(0, BI)
        a = tl.load(act_ptr + p * I + i).to(tl.float32)
        wb = tl.load(w2_ptr + e * W2_E + i[:, None] * H + h[None, :])
        sc = tl.load(s2_ptr + e * S2_E + (i0 // 128) * (H // 128) + (h0 // 128)).to(tl.float32)
        acc += tl.sum(a[:, None] * (_e4m3_uint8_to_f32(wb) * sc), axis=0)
    tl.store(slot_ptr + r * slot_ld + t * out_ld + h, acc * w)


@triton.jit
def _reduce_ranks_kernel(slot_ptr, out_ptr, slot_ld, out_ld, K,
                         H: tl.constexpr, BH: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    acc = tl.zeros((BH,), dtype=tl.float32)
    for r in range(K):                        # 固定顺序
        acc += tl.load(slot_ptr + r * slot_ld + t * out_ld + h)
    tl.store(out_ptr + t * out_ld + h, acc)
