# SPDX-License-Identifier: Apache-2.0
"""xtu KV 诊断转储（默认完全关闭；支持"运行时触发文件"，避免为开一次转储而重启服务）。

用途：把一个 prefill 请求写进 paged 缓存的**原始字节**落盘，供"健康进程 vs 退化进程"
对同一 prompt 逐位比对。

## 两种开启方式

1. **触发文件**（推荐；服务可用生产口径启动，转储按需开关，**不需要重启**）：
       echo "<目录> <tag> <seqraw列表>" > /tmp/xtu_kv_dump_on
       rm -f /tmp/xtu_kv_dump_on     # 关闭
   触发文件存在时**覆盖**环境变量的目录/tag/seqraw。
2. **环境变量**（进程启动时定死，改动需重启）：
       XIAOTU_KV_DUMP=<目录>  XIAOTU_KV_DUMP_TAG=<tag>  XIAOTU_KV_DUMP_SEQRAW=<逗号列表>

## 过滤（两种方式共用）

    XIAOTU_KV_DUMP_MASK=<子串>       只转储 prefix 含该子串的层
    XIAOTU_KV_DUMP_MINLEN/MAXLEN     按 seq_len（= seq_raw // compress_ratio）的粗窗口
    XIAOTU_KV_DUMP_SEQRAW            **精确匹配 seq_raw**（优先于 MINLEN/MAXLEN）
    XIAOTU_KV_DUMP_MINQ              本批 prefill 新 token 数下限
    XIAOTU_KV_DUMP_MAX               每个 (prefix, kind) 最多转储几次
    XIAOTU_KV_DUMP_MAXROWS           每次最多行数

设计约束：capture 安全（捕获期一律关闭）；关闭时只多一次 stat；异常一律写 `_err.log`。
"""

import os

import torch

_DIR = os.environ.get("XIAOTU_KV_DUMP", "")
_MASK = os.environ.get("XIAOTU_KV_DUMP_MASK", "")
_TAG = os.environ.get("XIAOTU_KV_DUMP_TAG", "run")
_SEQRAW = os.environ.get("XIAOTU_KV_DUMP_SEQRAW", "")
_TRIGGER = os.environ.get("XIAOTU_KV_DUMP_TRIGGER", "/tmp/xtu_kv_dump_on")


def _int_env(name, default):
    try:
        return int(os.environ.get(name, "") or default)
    except Exception:  # noqa: BLE001
        return default


_MAXROWS = _int_env("XIAOTU_KV_DUMP_MAXROWS", 8192)
_MAXDUMPS = _int_env("XIAOTU_KV_DUMP_MAX", 2)
_MINLEN = _int_env("XIAOTU_KV_DUMP_MINLEN", 0)
_MAXLEN = _int_env("XIAOTU_KV_DUMP_MAXLEN", 0)
_MINQ = _int_env("XIAOTU_KV_DUMP_MINQ", 0)
_COUNTS: dict = {}
_NOTE_SEEN: dict = {}
_ERR_LOGGED = [0]


def _dyn():
    """触发文件存在 ⇒ 返回 (dir, tag, seqraw)。"""
    try:
        with open(_TRIGGER, "r") as f:
            parts = f.read().split()
    except Exception:  # noqa: BLE001
        return None
    if not parts:
        return None
    return (parts[0],
            parts[1] if len(parts) > 1 else _TAG,
            parts[2] if len(parts) > 2 else "",
            parts[3] if len(parts) > 3 else "",
            parts[4] if len(parts) > 4 else "")


def _eff():
    """生效配置 (dir, tag, seqraw, minlen, maxlen)；None = 关闭。"""
    dyn = _dyn()
    if dyn is not None:
        return dyn
    if not _DIR:
        return None
    return (_DIR, _TAG, _SEQRAW, "", "")


def _capturing() -> bool:
    """图捕获期禁止 host 同步（`.max()` / `.cpu()`）⇒ 一律视为关闭。"""
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:  # noqa: BLE001
        return False


def enabled(prefix: str = "") -> bool:
    if _capturing():
        return False
    eff = _eff()
    if eff is None:
        return False
    if _MASK and _MASK not in prefix:
        return False
    return True


def min_q() -> int:
    return _MINQ


def _seq_ok(seq_raw: int, seqraw_pat: str) -> bool:
    if not seqraw_pat or seqraw_pat == "-":
        return True
    return str(int(seq_raw)) in {x.strip() for x in seqraw_pat.split(",") if x.strip()}


def _san(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)[-80:]


def _reserve(prefix: str, kind: str, seq_len: int, eff=None):
    lo = _MINLEN
    hi = _MAXLEN
    if eff is not None:
        try:
            lo = int(eff[3]) if eff[3] else _MINLEN
            hi = int(eff[4]) if eff[4] else _MAXLEN
        except Exception:  # noqa: BLE001
            lo, hi = _MINLEN, _MAXLEN
    if seq_len < lo:
        return None
    if hi and seq_len > hi:
        return None
    key = (prefix, kind)
    n = _COUNTS.get(key, 0)
    if n >= _MAXDUMPS:
        return None
    _COUNTS[key] = n + 1
    return n


def log_error(where: str) -> None:
    """把钩子里的异常写到转储目录（每个进程最多 5 条），避免静默失败。"""
    import traceback
    try:
        if _ERR_LOGGED[0] >= 5:
            return
        _ERR_LOGGED[0] += 1
        eff = _eff()
        d = eff[0] if eff else "/tmp"
        tag = eff[1] if eff else "-"
        with open(os.path.join(d, "_err.log"), "a") as f:
            f.write("=== %s pid=%s %s\n%s\n" % (where, os.getpid(), tag,
                                               traceback.format_exc()))
    except Exception:  # noqa: BLE001
        pass


def note(prefix: str, q_len: int, seq_len_raw: int, compress_ratio: int) -> None:
    """记录每一次 prefill 的过滤输入（全进程上限 5000 行）。"""
    eff = _eff()
    if eff is None or _capturing():
        return
    n = _NOTE_SEEN.get("__all__", 0)
    if n >= 5000:
        return
    _NOTE_SEEN["__all__"] = n + 1
    try:
        with open(os.path.join(eff[0], "_trace.log"), "a") as f:
            f.write("%s tag=%s pid=%s q_len=%d seq_raw=%d cr=%d seq=%d MINQ=%d MINLEN=%d "
                    "MAXLEN=%d MAXDUMPS=%d SEQRAW=%s enabled=%s\n"
                    % (prefix, eff[1], os.getpid(), q_len, seq_len_raw, compress_ratio,
                       seq_len_raw // max(1, compress_ratio), _MINQ, _MINLEN, _MAXLEN,
                       _MAXDUMPS, eff[2], enabled(prefix)))
    except Exception:  # noqa: BLE001
        pass


def dump_paged(prefix: str, kind: str, k_cache: torch.Tensor,
               block_table_row: torch.Tensor, seq_len: int,
               block_size: int, extra: dict | None = None,
               seq_len_raw: int | None = None) -> None:
    """按块表转储一个请求的 paged 缓存行（原始字节）。"""
    if not enabled(prefix):
        return
    eff = _eff()
    raw = int(seq_len_raw if seq_len_raw is not None else seq_len)
    if not _seq_ok(raw, eff[2]):
        return
    idx = _reserve(prefix, kind, int(seq_len), eff)
    if idx is None:
        return
    n_rows = min(int(seq_len), _MAXROWS)
    if n_rows <= 0:
        return
    nb = (n_rows + int(block_size) - 1) // int(block_size)
    bt = block_table_row[:nb].detach().to("cpu").long()
    dev = k_cache.device
    pages = k_cache.index_select(0, bt.to(dev))
    mat = pages.reshape(nb * int(block_size), -1)[:n_rows].to("cpu").contiguous()
    rec = {
        "prefix": prefix, "kind": kind, "index": idx, "tag": eff[1],
        "pid": os.getpid(), "seq_len": int(seq_len), "seq_raw": raw,
        "block_size": int(block_size), "block_table": bt,
        "n_rows": int(n_rows), "rows": mat,
        "row_bytes": int(mat.shape[-1]), "dtype": str(k_cache.dtype),
    }
    if extra:
        for k, v in extra.items():
            rec[k] = v.detach().to("cpu") if torch.is_tensor(v) else v
    torch.save(rec, os.path.join(eff[0], "%s-%s-%s-s%d-i%02d.pt"
                                 % (eff[1], _san(prefix), _san(kind), raw, idx)))


def dump_slots(prefix: str, kind: str, k_cache: torch.Tensor,
               slot_mapping: torch.Tensor, extra: dict | None = None,
               seq_len_override: int | None = None,
               positions: torch.Tensor | None = None) -> None:
    """按 slot 映射转储一个请求的 paged 缓存行（原始字节）。"""
    if not enabled(prefix):
        return
    eff = _eff()
    if seq_len_override is None and positions is not None:
        seq_len_override = int(positions.max()) + 1
    if seq_len_override is not None and not _seq_ok(int(seq_len_override), eff[2]):
        return
    slots = slot_mapping.detach().to("cpu").long()
    slots = slots[slots >= 0]
    idx = _reserve(prefix, kind, int(slots.numel()), eff)
    if idx is None:
        return
    slots = slots[: _MAXROWS]
    if slots.numel() == 0:
        return
    flat = k_cache.reshape(-1, k_cache.shape[-1])
    mat = flat.index_select(0, slots.to(k_cache.device)).to("cpu").contiguous()
    rec = {
        "prefix": prefix, "kind": kind, "index": idx, "tag": eff[1],
        "pid": os.getpid(), "seq_raw": int(seq_len_override or slots.numel()),
        "block_size": int(k_cache.shape[1]),
        "slots": slots, "n_rows": int(slots.numel()), "rows": mat,
        "row_bytes": int(mat.shape[-1]), "dtype": str(k_cache.dtype),
    }
    if extra:
        for k, v in extra.items():
            rec[k] = v.detach().to("cpu") if torch.is_tensor(v) else v
    torch.save(rec, os.path.join(eff[0], "%s-%s-%s-s%d-i%02d.pt"
                                 % (eff[1], _san(prefix), _san(kind),
                                    int(rec["seq_raw"]), idx)))
