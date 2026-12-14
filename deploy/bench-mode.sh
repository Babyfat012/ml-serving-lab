#!/bin/sh
# Bật/tắt chế độ đo: chặn user thật ở Nginx (503 + trang bảo trì) để họ không chen vào số đo.
#   sudo bench-mode.sh on | off | status
# bench.py trên VM gọi thẳng 127.0.0.1:9000, không qua Nginx → không bị chặn.
set -eu
FLAG=/var/www/llm/bench-mode.on
METRICS=http://127.0.0.1:9000/metrics   # vLLM qua tunnel; /metrics không cần API key

busy() {  # số request đang chạy + đang chờ trong vLLM
    curl -s -m 3 "$METRICS" 2>/dev/null \
      | awk '/^vllm:num_requests_(running|waiting)\{/ {s += $2} END {print s + 0}'
}

case "${1:-status}" in
    on)
        touch "$FLAG"
        echo "Đã chặn user mới. Chờ các request đang chạy xong..."
        i=0
        while [ "$(busy)" != "0" ] && [ $i -lt 60 ]; do sleep 2; i=$((i + 1)); done
        [ "$(busy)" = "0" ] && echo "vLLM rảnh, đo được rồi." || echo "CẢNH BÁO: vLLM vẫn bận sau 120 s."
        ;;
    off) rm -f "$FLAG" ;;
    status) ;;
    *) echo "Cách dùng: $0 on|off|status" >&2; exit 1 ;;
esac
[ -f "$FLAG" ] && echo "bench-mode: ON" || echo "bench-mode: OFF"
