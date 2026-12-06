#!/system/bin/sh
# SnapMoE persistent watchdog loop (/data/adb/mc5/mc5_supervisor.sh)
# Consumes 0.0% CPU while idle (blocks on child PID via wait).
D=/data/adb/mc5
PIDFILE=$D/mc5_hybrid.pid
SUP_PIDFILE=$D/supervisor.pid
LOG=$D/mc5_server.log
STOPFLAG=$D/disabled

echo $$ > "$SUP_PIDFILE"

BOOT_WAIT=0
while [ "$(getprop sys.boot_completed)" != "1" ]; do
    sleep 2
    BOOT_WAIT=$((BOOT_WAIT + 2))
    [ $BOOT_WAIT -ge 180 ] && break
done

UPTIME_S=$(cut -d. -f1 /proc/uptime 2>/dev/null || echo 999)
if [ "$UPTIME_S" -lt 60 ]; then
    sleep 15
fi

while [ ! -f "$STOPFLAG" ]; do
    MODEL=/data/adb/mc5/models/minicpm5_v2_q25.mc5
    HOST=127.0.0.1
    PORT=18080
        CTX=131072
    KV_TYPE=q8q4
    KV_SLOTS=4
    KV_MAX_MB=1536
    RAM_MB=2800
    THREADS=6
    SPEC=ngram
    DRAFT_K=15
    EXP_MASS=1.0
    IDLE_UNLOAD=180
    MODEL_NAME=minicpm5-15b-a2.5b
    [ -f "$D/config.env" ] && . "$D/config.env"

    if [ ! -f "$MODEL" ]; then
        echo "[$(date '+%F %T')] [snapmoe] waiting for model $MODEL..."
        sleep 5
        continue
    fi

    LOG_SZ=$(wc -c < "$LOG" 2>/dev/null || echo 0)
    [ "$LOG_SZ" -gt 5242880 ] && : > "$LOG"

    echo "[$(date '+%F %T')] [snapmoe] starting mc5_hybrid on http://${HOST}:${PORT} (ctx=${CTX}, kv=${KV_TYPE}, ram=${RAM_MB}MB, idle=${IDLE_UNLOAD}s, model=$(basename "$MODEL"))"
    cd "$D"
    LD_LIBRARY_PATH="$D/lib:/vendor/lib64" \
    ADSP_LIBRARY_PATH="$D/lib:/vendor/lib/rfsa/adsp:/vendor/lib/rfsa/dsp/sdk" \
    GGML_HEXAGON_USE_HMX=1 \
    GGML_HEXAGON_OPQUEUE=16 \
    GGML_HEXAGON_OPPOLL=1 \
    "$D/bin/mc5_hybrid" \
        -m "$MODEL" \
        --serve --host "$HOST" --port "$PORT" --model-name "$MODEL_NAME" \
        --no-gpu --threads "$THREADS" --ram-mb "$RAM_MB" -c "$CTX" --kv-type "$KV_TYPE" --kv-slots "$KV_SLOTS" --kv-max-mb "$KV_MAX_MB" \
        --spec "$SPEC" --draft-k "$DRAFT_K" --exp-mass "$EXP_MASS" --idle-unload "$IDLE_UNLOAD" &
    CHILD=$!
    echo "$CHILD" > "$PIDFILE"
    wait "$CHILD"
    RC=$?
    rm -f "$PIDFILE"
    echo "[$(date '+%F %T')] [snapmoe] mc5_hybrid exited rc=$RC"
    [ -f "$STOPFLAG" ] && break
    sleep 10
done
rm -f "$SUP_PIDFILE"
