#!/usr/bin/env bash
# 自测：scripts/check_instance_fresh.sh 的判据分支（离线，用假 /metrics 文本）
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$HERE/check_instance_fresh.sh"
TD="$(mktemp -d)"; trap 'rm -rf "$TD"' EXIT

ok_metrics="$TD/ok.txt"
cat > "$ok_metrics" <<'EOF'
vllm:request_success_total{model_name="x"} 1.0
vllm:num_gpu_blocks{model_name="x"} 21330
vllm:enable_prefix_caching{model_name="x"} True
EOF
label_metrics="$TD/label.txt"
cat > "$label_metrics" <<'EOF'
vllm:request_success_total 0
vllm:num_gpu_blocks="21330"
vllm:enable_prefix_caching="False"
EOF
dirty="$TD/dirty.txt"
cat > "$dirty" <<'EOF'
vllm:request_success_total{model_name="x"} 42.0
vllm:num_gpu_blocks{model_name="x"} 21330
vllm:enable_prefix_caching{model_name="x"} True
EOF
noblk="$TD/noblk.txt"
cat > "$noblk" <<'EOF'
vllm:request_success_total 0
EOF

fails=0
chk() { # $1=描述 $2=期望rc $3...=参数
    local desc="$1" want="$2"; shift 2
    bash "$S" "$@" >/dev/null 2>&1; local rc=$?
    if [ "$rc" = "$want" ]; then echo "  ✅ $desc (rc=$rc)"; else echo "  ❌ $desc 期望 rc=$want 实得 $rc"; fails=$((fails+1)); fi
}

chk "值式指标 + 零历史"            0 --metrics-file "$ok_metrics" --pid 111
chk "标签式指标 + PC=off 相符"      0 --metrics-file "$label_metrics" --pid 111 --expect-pc off
chk "有历史（success=42）"          1 --metrics-file "$dirty" --pid 111
chk "PC 要求 on 但实为 off"         1 --metrics-file "$label_metrics" --pid 111 --expect-pc on
chk "缺 num_gpu_blocks"             1 --metrics-file "$noblk" --pid 111
chk "PC 参数非法"                   2 --metrics-file "$ok_metrics" --pid 111 --expect-pc maybe

if [ "$fails" -ne 0 ]; then echo "❌ $fails 个用例失败"; exit 1; fi
echo "✅ check_instance_fresh 6 个用例全部通过"
