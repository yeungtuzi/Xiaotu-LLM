#!/usr/bin/env python3
"""把 KV 诊断转储钩子装进（或撤回出）远端 vLLM 树。

⚠️ 该脚本**由本地（唯一真源）单向部署到远端执行**，不在远端改代码：
   本地 `patches/diag/files/xtu_kv_dump.py` 是钩子模块本体，
   本脚本负责把它拷进 vLLM 树，并在两处调用点插入带标记的代码块。

插入点（均带 `# >>> xtu_kv_dump` / `# <<< xtu_kv_dump` 标记，幂等、可撤回）：

  1. `vllm/models/deepseek_v41/nvidia/flashmla.py::_forward_prefill`
     —— 压缩 KV 缓存 gather 之后，按块表转储原始行；
  2. `vllm/models/deepseek_v41/common/ops/indexer_k_store.py::indexer_k_norm_rope_store`
     —— 函数末尾（paged store 之后），按 slot 转储 indexer K 原始行。

用法：
    python3 apply_kv_dump.py --vllm-root /home/user/lvllm/process_data/ref/repos/vllm-mainline
    python3 apply_kv_dump.py --vllm-root ... --check
    python3 apply_kv_dump.py --vllm-root ... --revert
"""
import argparse
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
MODULE_SRC = HERE / "files" / "xtu_kv_dump.py"

MARK_BEGIN = "# >>> xtu_kv_dump (auto-inserted by patches/diag/apply_kv_dump.py)"
MARK_END = "# <<< xtu_kv_dump"

HOOK_PREFILL = '''{b}
                try:
                    from vllm.models.deepseek_v41.common.ops import xtu_kv_dump as _xkd
                    _xkd.note(self.prefix, int(q.shape[0]), int(seq_lens[0]),
                              int(self.compress_ratio))
                    if _xkd.enabled(self.prefix) and q.shape[0] >= _xkd.min_q():
                        _xkd.dump_paged(
                            self.prefix, "compressed", compressed_k_cache,
                            attn_metadata.block_table[num_decodes],
                            int(seq_lens[0]) // self.compress_ratio,
                            attn_metadata.block_size // self.compress_ratio,
                            extra={{"slot_mapping": attn_metadata.slot_mapping}},
                            seq_len_raw=int(seq_lens[0]))
                except Exception:
                    try:
                        from vllm.models.deepseek_v41.common.ops.xtu_kv_dump import log_error as _xtu_err
                    except Exception:
                        _xtu_err = None
                    if _xtu_err is not None:
                        _xtu_err("prefill")
                {e}
'''.format(b=MARK_BEGIN, e=MARK_END)

HOOK_INDEXER = '''    {b}
    try:
        from . import xtu_kv_dump as _xkd
        if _xkd.enabled("indexer_k"):
            _xkd.dump_slots("indexer_k", "indexer_k", k_cache, kv_slot_mapping,
                            positions=positions)
    except Exception:
        try:
            from .xtu_kv_dump import log_error as _xtu_err
        except Exception:
            _xtu_err = None
        if _xtu_err is not None:
            _xtu_err("indexer_k")
    {e}
'''.format(b=MARK_BEGIN, e=MARK_END)

HOOK_MQA = '''
{b}
        try:
            from vllm.models.deepseek_v41.common.ops import xtu_kv_dump as _xkd
            _xkd.note(self.prefix + ".mqa", int(q.shape[0]), int(q.shape[0]),
                      int(getattr(self, "compress_ratio", 0) or 0))
        except Exception:
            try:
                from vllm.models.deepseek_v41.common.ops.xtu_kv_dump import log_error as _xtu_err
            except Exception:
                _xtu_err = None
            if _xtu_err is not None:
                _xtu_err("mqa")
        {e}
'''.format(b=MARK_BEGIN, e=MARK_END)

TARGETS = [
    ("vllm/models/deepseek_v41/nvidia/flashmla.py",
     "        num_decodes = swa_metadata.num_decodes\n        num_prefills = swa_metadata.num_prefills\n",
     HOOK_MQA, True),
    # (相对路径, 锚点, 钩子, 是否插在锚点之后)
    ("vllm/models/deepseek_v41/nvidia/flashmla.py",
     "                    offset=0,\n                )\n", HOOK_PREFILL, True),
    ("vllm/models/deepseek_v41/common/ops/indexer_k_store.py",
     "\n\n@triton.jit\ndef _indexer_k_norm_rope_quant_store_kernel(", HOOK_INDEXER, False),
]


def strip_blocks(text: str) -> str:
    out, depth = [], 0
    for line in text.splitlines(keepends=True):
        if MARK_BEGIN in line:
            depth += 1
            continue
        if MARK_END in line and depth:
            depth -= 1
            continue
        if depth == 0:
            out.append(line)
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-root", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()
    root = pathlib.Path(a.vllm_root)
    if not (root / "vllm").is_dir():
        print("⛔ 不是 vLLM 树：%s" % root, file=sys.stderr)
        return 2
    mod_dst = root / "vllm/models/deepseek_v41/common/ops/xtu_kv_dump.py"

    if a.check:
        ok = mod_dst.is_file()
        for i, tgt in enumerate(TARGETS):
            rel = tgt[0]
            txt = (root / rel).read_text()
            n = txt.count("%s [%d]" % (MARK_BEGIN, i))
            print("%-70s markers[%d]=%d" % (rel, i, n))
            ok = ok and n == 1
        print("module=%s" % ("present" if mod_dst.is_file() else "MISSING"))
        return 0 if ok else 1

    if a.revert:
        for rel, anchor, hook, after in TARGETS:
            p = root / rel
            p.write_text(strip_blocks(p.read_text()))
        if mod_dst.is_file():
            mod_dst.unlink()
        print("✓ reverted")
        return 0

    shutil.copyfile(MODULE_SRC, mod_dst)
    for i, (rel, anchor, hook, after) in enumerate(TARGETS):
        mb = "%s [%d]" % (MARK_BEGIN, i)
        hook = hook.replace(MARK_BEGIN, mb)
        p = root / rel
        txt = p.read_text()
        if mb in txt:
            print("  (already applied) %s [%d]" % (rel, i))
            continue
        if txt.count(anchor) != 1:
            print("⛔ 锚点不唯一/缺失（%d 次）：%s :: %r"
                  % (txt.count(anchor), rel, anchor[:40]), file=sys.stderr)
            return 3
        p.write_text(txt.replace(anchor, anchor + hook if after else hook + anchor))
        print("✓ inserted %s" % rel)
    print("✓ done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
