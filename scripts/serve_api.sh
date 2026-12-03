#!/bin/bash
# 任一监听进程退出时一同重启，确保 HTTP 图片和 HTTPS API 使用同一版商品库。
set -u
python=/opt/conda/bin/python
"$python" -m uvicorn vending.product_images:media_app --host 0.0.0.0 --port 8089 &
media_pid=$!
"$python" -m uvicorn vending.api:app --host 0.0.0.0 --port 8768 \
    --ssl-certfile /workspace/data/tls.crt --ssl-keyfile /workspace/data/tls.key &
api_pid=$!
trap 'kill -TERM "$media_pid" "$api_pid" 2>/dev/null || true' TERM INT EXIT
wait -n
status=$?
kill -TERM "$media_pid" "$api_pid" 2>/dev/null || true
wait
exit "$status"
