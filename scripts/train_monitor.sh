#!/bin/bash
# ------------------------------------------------------------------------
# RF-DETR training auto-monitor.
# Runs in the background and writes state lines to $MONITOR_LOG. Detects:
#   1. Training process exit (normal or abnormal) -> reports final state.
#   2. GPU VRAM > 90% -> immediate alert.
#   3. Every 10 epochs -> records a progress line.
# ------------------------------------------------------------------------
set -u

OUT_DIR="/home/liu/fyh/rf-detr/output/rfdetr_nano_coco"
TRAIN_LOG="$OUT_DIR/train.log"
MONITOR_LOG="$OUT_DIR/monitor.log"
PID_FILE="$OUT_DIR/train.pid"
VRAM_LIMIT_PCT=90

write() { echo "$(date '+%Y-%m-%d %H:%M:%S') $1" >> "$MONITOR_LOG"; }

write "monitor started (pid $$)"

# Wait for pid file + process to exist.
for i in $(seq 1 30); do
    [ -f "$PID_FILE" ] && PID=$(cat "$PID_FILE") && kill -0 "$PID" 2>/dev/null && break
    sleep 2
done
[ -n "${PID:-}" ] || { write "FATAL: no training pid found in $PID_FILE"; exit 1; }
write "tracking training pid $PID"

last_epoch_checkpoint=""
vram_alerted=0

while true; do
    # 1. Process liveness.
    if ! kill -0 "$PID" 2>/dev/null; then
        write "PROCESS_EXIT pid=$PID"
        # Did it finish all 100 epochs?
        if grep -q "output_dir=" "$TRAIN_LOG" 2>/dev/null; then
            write "STATUS=NORMAL_FINISH (found output_dir line)"
        else
            write "STATUS=ABNORMAL_EXIT (no completion marker)"
        fi
        # Best model info.
        best_line=$(grep -oE "Best regular checkpoint.*value=[0-9.]+" "$TRAIN_LOG" 2>/dev/null | tail -1)
        write "BEST_REGULAR=$best_line"
        ema_line=$(grep -oE "Best EMA.*value=[0-9.]+" "$TRAIN_LOG" 2>/dev/null | tail -1)
        write "BEST_EMA=$ema_line"
        exit 0
    fi

    # 2. VRAM alert.
    gpu_line=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null)
    mem_used=$(echo "$gpu_line" | cut -d',' -f1 | tr -d ' ')
    mem_total=$(echo "$gpu_line" | cut -d',' -f2 | tr -d ' ')
    gpu_util=$(echo "$gpu_line" | cut -d',' -f3 | tr -d ' ')
    if [ -n "${mem_total:-}" ] && [ "$mem_total" -gt 0 ]; then
        pct=$((mem_used * 100 / mem_total))
        if [ "$pct" -ge "$VRAM_LIMIT_PCT" ] && [ "$vram_alerted" -eq 0 ]; then
            write "VRAM_ALERT used=${mem_used}MiB total=${mem_total}MiB pct=${pct}% util=${gpu_util}%"
            vram_alerted=1
        elif [ "$pct" -lt "$VRAM_LIMIT_PCT" ]; then
            vram_alerted=0
        fi
    fi

    # 3. Per-epoch checkpoint detection (archive checkpoints every checkpoint_interval epochs).
    # The last {epoch} archive file reveals how many epochs completed.
    latest_epoch=$(ls "$OUT_DIR"/checkpoint_*.ckpt 2>/dev/null | grep -oE 'checkpoint_[0-9]+\.ckpt' | grep -oE '[0-9]+' | sort -n | tail -1)
    if [ -n "$latest_epoch" ] && [ "$latest_epoch" != "$last_epoch_checkpoint" ]; then
        last_epoch_checkpoint="$latest_epoch"
        # Every 10 epochs -> progress line (reported to user by the agent).
        if [ $((latest_epoch % 10)) -eq 0 ]; then
            best=$(grep -oE "value=[0-9.]+" "$TRAIN_LOG" 2>/dev/null | tail -1)
            write "EPOCH_$latest_epoch best_val=$best gpu_used=${mem_used}MiB util=${gpu_util}%"
        fi
    fi

    sleep 30
done
