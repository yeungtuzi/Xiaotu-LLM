#!/usr/bin/env bash
# check_instance_fresh.sh —— 「实例是否零历史」的机械判据（判据纪律的执行点）
#
# 来由（台账 #547/#563/#568）：多次因为**复用被污染的实例**得出假结论
#   （同一实例连跑 D 再跑 B ⇒ B 0/4；soak 后实例崩溃却当成“满载超时”）。
# 当时只写了纪律，没有机械执行点 ⇒ 于是又犯。本脚本就是那个执行点。
#
# 用法：
#   bash scripts/check_instance_fresh.sh [--port 8700] [--max-success 1] [--expect-pc on|off|any]
#        [--pid-file <文件>] [--pid <PID>]
#   bash scripts/check_instance_fresh.sh --metrics-file <本地 /metrics 文本> --pid 123   # 离线自测
#
# 判据（全部满足才算“零历史”，exit 0）：
#   1. 能取到进程 pid（端口归属或显式给出），且该 pid 存活；
#   2. /metrics 里 `request_success_total` ≤ --max-success（默认 1，允许 1 次就绪探测）；
#   3. /metrics 里能读到 `num_gpu_blocks` 与 `enable_prefix_caching`；
#   4. --expect-pc 给定时，`enable_prefix_caching` 必须与之相符。
#
# 退出码：0=零历史；1=不满足（原因打印在最后一行）；2=参数/依赖缺失。
set -uo pipefail

PORT=8700
MAX_SUCCESS=1
EXPECT_PC=any
METRICS_FILE=""
PID_OVERRIDE=""
PID_FILE=""

while [ $# -gt 0 ]; do
    case "$1" in
        --port) PORT="$2"; shift 2 ;;
        --max-success) MAX_SUCCESS="$2"; shift 2 ;;
        --expect-pc) EXPECT_PC="$2"; shift 2 ;;
        --metrics-file) METRICS_FILE="$2"; shift 2 ;;
        --pid) PID_OVERRIDE="$2"; shift 2 ;;
        --pid-file) PID_FILE="$2"; shift 2 ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        *) echo "未知参数 '$1'" >&2; exit 2 ;;
    esac
done

fail() { echo "❌ 非零历史：$1"; exit 1; }

# ---- 1) pid ----
pid=""
if [ -n "$PID_OVERRIDE" ]; then
    pid="$PID_OVERRIDE"
elif [ -n "$PID_FILE" ] && [ -f "$PID_FILE" ]; then
    pid="$(tr -dc '0-9' < "$PID_FILE")"
else
    # 端口派生（SS 的 pid 字段形如 users:(("python",pid=1234,fd=7))）
    line="$(ss -ltnp 2>/dev/null | grep -F ":${PORT} " | head -1)"
    pid="$(printf '%s' "$line" | sed -n 's/.*pid=\([0-9]\+\).*/\1/p')"
fi
[ -n "$pid" ] || fail "取不到端口 ${PORT} 的 pid（服务未起，或 ss 无权限）"
if [ -n "$PID_OVERRIDE" ] || [ -n "$METRICS_FILE" ]; then
    :   # 离线/显式场景不强制校验存活
else
    kill -0 "$pid" 2>/dev/null || fail "pid=$pid 不存在"
fi

# ---- 2) metrics ----
if [ -n "$METRICS_FILE" ]; then
    [ -f "$METRICS_FILE" ] || { echo "缺少 $METRICS_FILE" >&2; exit 2; }
    metrics="$(cat "$METRICS_FILE")"
else
    metrics="$(curl -s --max-time 8 "http://127.0.0.1:${PORT}/metrics" || true)"
fi
[ -n "$metrics" ] || fail "取不到 /metrics（服务忙或已崩；注意满载时 /health 也可能超时，见台账 #567）"

# request_success_total 可能带标签，取第一个数值
succ="$(printf '%s\n' "$metrics" | grep -oE 'request_success_total[^ ]* [0-9.e+]+' | awk '{print $NF}' | head -1)"
[ -n "$succ" ] || fail "/metrics 里没有 request_success_total"
# 允许 1 这种浮点写法
succ_i="$(printf '%.0f' "$succ" 2>/dev/null || echo "$succ")"
[ "$succ_i" -le "$MAX_SUCCESS" ] 2>/dev/null || fail "request_success_total=${succ_i} > ${MAX_SUCCESS}（该实例已有历史）"

# num_gpu_blocks 有两种暴露形态：标签式 `num_gpu_blocks="21330"` 或值式 `num_gpu_blocks{...} 21330`
blk="$(printf '%s\n' "$metrics" | grep -oE 'num_gpu_blocks="[0-9]+"' | head -1)"
if [ -z "$blk" ]; then
    blk="$(printf '%s\n' "$metrics" | grep -oE 'num_gpu_blocks\{[^}]*\} [0-9]+' | awk '{print "num_gpu_blocks=\""$NF"\""}' | head -1)"
fi
[ -n "$blk" ] || fail "/metrics 里没有 num_gpu_blocks（口径读不出）"

# enable_prefix_caching 同理
pc="$(printf '%s\n' "$metrics" | grep -oE 'enable_prefix_caching="[A-Za-z]+"' | head -1)"
if [ -z "$pc" ]; then
    pc="$(printf '%s\n' "$metrics" | grep -oE 'enable_prefix_caching\{[^}]*\} [A-Za-z0-9]+' | awk '{print "enable_prefix_caching=\""$NF"\""}' | head -1)"
fi
[ -n "$pc" ] || fail "/metrics 里没有 enable_prefix_caching"

pcval="${pc#*=\"}"; pcval="${pcval%\"}"
case "$EXPECT_PC" in
    any) : ;;
    on)  [ "$pcval" = "True" ] || fail "enable_prefix_caching=${pcval}，要求 on" ;;
    off) [ "$pcval" = "False" ] || fail "enable_prefix_caching=${pcval}，要求 off" ;;
    *) echo "--expect-pc 只能是 on/off/any" >&2; exit 2 ;;
esac

echo "✅ 零历史：pid=${pid} request_success_total=${succ_i} ${blk} ${pc} (port=${PORT}, max_success=${MAX_SUCCESS})"
exit 0
