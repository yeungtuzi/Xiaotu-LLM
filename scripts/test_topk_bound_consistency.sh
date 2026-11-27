#!/usr/bin/env bash
# 自测：check_topk_bound_consistency.py 能否抓到“切片块表 + 全局请求号、无保护”的模式。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/vllm_xiaotu_moe/mainline_shims.py"
BAK="$(mktemp)"; cp "$SRC" "$BAK"
restore() { cp "$BAK" "$SRC"; rm -f "$BAK"; }
trap restore EXIT
fails=0

# 1) 当前源码应通过
if ! python3 "$ROOT/scripts/check_topk_bound_consistency.py" >/dev/null 2>&1; then
    echo "  ❌ 当前源码应当通过检查"; fails=$((fails+1))
fi

# 2) 注入“无保护的切片”样本 ⇒ 必须被抓到
{
  printf '\n\ndef _bad_example():\n    bt = attn_metadata.block_table[:num_decodes]\n'
  printf '    return compute_global_topk_indices_and_lens(x, y, bt, 128, z)\n'
} >> "$SRC"
if python3 "$ROOT/scripts/check_topk_bound_consistency.py" >/dev/null 2>&1; then
    echo "  ❌ 无保护的切片样本应当被抓到（却通过了）"; fails=$((fails+1))
fi

# 3) 恢复后应重新通过
restore; trap - EXIT
if ! python3 "$ROOT/scripts/check_topk_bound_consistency.py" >/dev/null 2>&1; then
    echo "  ❌ 恢复后应当通过"; fails=$((fails+1))
fi

if [ "$fails" -ne 0 ]; then echo "❌ $fails 个用例失败"; exit 1; fi
echo "✅ topk 边界一致性检查 3 个用例全部通过"
