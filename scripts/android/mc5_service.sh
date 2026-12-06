#!/system/bin/sh
# SnapMoE — Magisk boot persistent service (/data/adb/service.d/mc5_server.sh)
# Loopback-only http://127.0.0.1:18080 (OpenAI + Anthropic API)
# Prime CPU cores 6..7 stay 100% FREE; idle CPU = 0.0%; DSP = 780 MB.

D=/data/adb/mc5
PIDFILE=$D/mc5_hybrid.pid
SUP_PIDFILE=$D/supervisor.pid
LOG=$D/mc5_server.log
STOPFLAG=$D/disabled

[ -f "$STOPFLAG" ] && exit 0

if [ -f "$PIDFILE" ]; then
    P=$(cat "$PIDFILE" 2>/dev/null)
    if [ -n "$P" ] && kill -0 "$P" 2>/dev/null && grep -q mc5_hybrid "/proc/$P/cmdline" 2>/dev/null; then
        exit 0
    fi
fi
if [ -f "$SUP_PIDFILE" ]; then
    SP=$(cat "$SUP_PIDFILE" 2>/dev/null)
    if [ -n "$SP" ] && kill -0 "$SP" 2>/dev/null && grep -q mc5_supervisor "/proc/$SP/cmdline" 2>/dev/null; then
        exit 0
    fi
fi

setsid /system/bin/sh "$D/mc5_supervisor.sh" < /dev/null >> "$LOG" 2>&1 &
