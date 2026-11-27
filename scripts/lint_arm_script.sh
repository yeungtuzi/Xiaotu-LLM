#!/usr/bin/env bash
# lint_arm_script.sh —— 检查“实验臂脚本”是否会踩已知的坑（每条都对应一次真实浪费）
#
# 用法： bash scripts/lint_arm_script.sh <arm_script.sh> [...]
# 退出码：0=全部通过；1=发现问题（逐条打印）；2=参数错误
#
# 检查项（全部来自 2026-11-14 一晚的实际教训）：
#   L1  长跑 python 的输出被接给 `| tail` / `| grep` ⇒ 会缓冲到进程结束（台账 #573）
#   L2  `+额外参数` 被拆成两个 argv（`"+" "--flag=..."`）⇒ 引擎直接拒（#594）
#   L3  CUDAGRAPH_MODE 取了非法值（只有 NONE/PIECEWISE/FULL/FULL_DECODE_ONLY/FULL_AND_PIECEWISE）
#   L4  `--maxtok` < 128 ⇒ 答案容易被截断，`finish=length` 会被误判成答错（#545）
#   L5  脚本里没有 `check_instance_fresh.sh` 调用 ⇒ 无法证明实例“零历史”（#584/#586）
#   L6  `--speculative-config` 想靠 ALLOW_EXTRA_OVERRIDE 旁路 ⇒ 无效（#595）
set -uo pipefail

[ $# -ge 1 ] || { echo "用法: bash scripts/lint_arm_script.sh <arm_script.sh> ..." >&2; exit 2; }

fails=0
for f in "$@"; do
    [ -f "$f" ] || { echo "⚠️ 跳过（不存在）：$f"; continue; }
    echo "== $f"
    bad_here=0
    hit() { echo "  ❌ $1"; bad_here=1; }

    # L1: 长跑 python 后接 | tail / | grep
    if grep -nE 'python3?[^|]*\|[[:space:]]*(tail|grep|sed)[[:space:]]' "$f" >/dev/null 2>&1; then
        hit "L1 长跑 python 的输出被管道接给 tail/grep（会缓冲到进程结束，看不到进度）"
        grep -nE 'python3?[^|]*\|[[:space:]]*(tail|grep|sed)[[:space:]]' "$f" | head -2 | sed 's/^/       /'
    fi

    # L2: "+" 与参数分开写
    if grep -nE '"\+"[[:space:]]+"--' "$f" >/dev/null 2>&1; then
        hit "L2 \`+\` 与参数分成两个 argv（必须写成 \"+--flag=值\"）"
    fi

    # L3: CUDAGRAPH_MODE 非法值
    while IFS= read -r v; do
        case "$v" in
            NONE|PIECEWISE|FULL|FULL_DECODE_ONLY|FULL_AND_PIECEWISE|"") : ;;
            *) hit "L3 CUDAGRAPH_MODE='$v' 非法（NONE/PIECEWISE/FULL/FULL_DECODE_ONLY/FULL_AND_PIECEWISE）" ;;
        esac
    done < <(grep -oE 'CUDAGRAPH_MODE=[A-Z_]+' "$f" 2>/dev/null | cut -d= -f2)

    # L4: maxtok < 128
    while IFS= read -r n; do
        if [ -n "$n" ] && [ "$n" -lt 128 ] 2>/dev/null; then
            hit "L4 --maxtok $n < 128（容易截断，finish=length 会被误判成答错）"
        fi
    done < <(grep -oE '\-\-maxtok[= ][0-9]+' "$f" 2>/dev/null | grep -oE '[0-9]+$')

    # L5: 没有零历史门
    if ! grep -q 'check_instance_fresh\.sh' "$f"; then
        hit "L5 未调用 check_instance_fresh.sh（无法证明实例零历史）"
    fi

    # L6: 想用 ALLOW_EXTRA_OVERRIDE 绕 --speculative-config
    if grep -q 'ALLOW_EXTRA_OVERRIDE' "$f" && grep -q 'speculative-config' "$f"; then
        hit "L6 ALLOW_EXTRA_OVERRIDE 对 --speculative-config **无效**（第一层保护无条件拒绝）"
    fi

    if [ "$bad_here" = "0" ]; then echo "  ✅ 无已知坑"; else fails=$((fails+1)); fi
done

if [ "$fails" -ne 0 ]; then echo "❌ $fails 个脚本存在问题"; exit 1; fi
echo "✅ 全部通过"
