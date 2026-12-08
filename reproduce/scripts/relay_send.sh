#!/usr/bin/env bash
# 中继发送器（通用版）：失败重试，但"已发出未读到回复"时立即停手，绝不重发
# 用法: bash scripts/relay_send.sh relay/outbox/001.md [PROJECT] [LOG]
set -u
FILE=${1:?用法: relay_send.sh <outbox.md> [project] [log]}
PROJ=${2:-NC-LLM-Psych}
LOG=${3:-/tmp/relay_send_$(basename "$FILE" .md).log}
RELAY=/home/star/文档/deepseek-harness/default-workspace/gpt-relay/gpt.py
echo "== start $(date '+%F %T') file=$FILE log=$LOG" >>"$LOG"
for i in $(seq 1 60); do
  ts=$(date '+%F %T')
  out=$(timeout 1260 python3 "$RELAY" send --project "$PROJ" --file "$FILE" --mode max --timeout 1200 2>&1)
  echo "[$ts #$i] $out" >>"$LOG"
  echo "$out" | grep -q "登录失败" && { sleep 45; continue; }
  echo "$out" | grep -q "超时未取到回复" && { echo "STOP: 已发出未读到回复 → 用 show --conversation 取回，勿重发" >>"$LOG"; exit 2; }
  echo "$out" | grep -q '"ok": true\|"ok":true\|cid' && { echo "DONE: $(date '+%F %T')" >>"$LOG"; exit 0; }
  sleep 30
done
echo "GAVEUP after 60 attempts $(date '+%F %T')" >>"$LOG"; exit 1
