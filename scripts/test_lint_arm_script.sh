#!/usr/bin/env bash
# 自测：scripts/lint_arm_script.sh 能否抓到 6 类已知坑、且不误报正常脚本。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LINT="$HERE/lint_arm_script.sh"
TD="$(mktemp -d)"; trap 'rm -rf "$TD"' EXIT
fails=0

bad="$TD/bad.sh"
cat > "$bad" <<'EOF'
#!/usr/bin/env bash
python3 -u /tmp/x.py | tail -5
bash scripts/serve_ds41.sh start TAG=prod "+" "--speculative-config={}"
CUDAGRAPH_MODE=EAGER
python3 scripts/probe_dump_long.py --maxtok 32
EOF
out=$(bash "$LINT" "$bad" 2>&1); rc=$?
for code in L1 L2 L3 L4 L5; do
    if ! printf '%s' "$out" | grep -q "$code"; then echo "  ❌ 坏脚本应命中 $code"; fails=$((fails+1)); fi
done
[ "$rc" = "1" ] || { echo "  ❌ 坏脚本应 exit 1，实得 $rc"; fails=$((fails+1)); }

good="$TD/good.sh"
cat > "$good" <<'EOF'
#!/usr/bin/env bash
bash scripts/check_instance_fresh.sh --port 8700 --max-success 1 | tail -1
python3 -u /tmp/x.py > /tmp/x.log 2>&1
bash scripts/serve_ds41.sh start TAG=prod CUDAGRAPH_MODE=NONE "+--x=1"
python3 scripts/probe_dump_long.py --maxtok 512
EOF
out=$(bash "$LINT" "$good" 2>&1); rc=$?
[ "$rc" = "0" ] || { echo "  ❌ 好脚本应 exit 0，实得 $rc"; printf '%s\n' "$out" | sed 's/^/      /'; fails=$((fails+1)); }

spec="$TD/spec.sh"
cat > "$spec" <<'EOF'
#!/usr/bin/env bash
bash scripts/check_instance_fresh.sh >/dev/null
env ALLOW_EXTRA_OVERRIDE=1 bash serve.sh "+--speculative-config={}"
python3 p.py --maxtok 256
EOF
out=$(bash "$LINT" "$spec" 2>&1)
printf '%s' "$out" | grep -q "L6" || { echo "  ❌ 应命中 L6（ALLOW_EXTRA_OVERRIDE 对 spec 无效）"; fails=$((fails+1)); }

if [ "$fails" -ne 0 ]; then echo "❌ $fails 个用例失败"; exit 1; fi
echo "✅ lint_arm_script 4 个用例全部通过"
