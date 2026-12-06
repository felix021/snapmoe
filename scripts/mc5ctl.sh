#!/usr/bin/env bash
# Control script for the Magisk persistent SnapMoE NPU-First HTTP daemon on Android
# Usage: ADB="adb -s <serial>" ./scripts/mc5ctl.sh {start|stop|restart|status|logs|enable|disable}
set -euo pipefail

ADB="${ADB:-adb}"
D="/data/adb/mc5"
SVC="/data/adb/service.d/mc5_server.sh"
PORT="${PORT:-18080}"

su_cmd() { $ADB shell "su -c '$1'"; }

case "${1:-status}" in
  start)
    su_cmd "rm -f $D/disabled && sh $SVC"
    sleep 5
    "$0" status
    ;;
  stop)
    su_cmd "touch $D/disabled; [ -f $D/supervisor.pid ] && kill \$(cat $D/supervisor.pid) 2>/dev/null || true; [ -f $D/mc5_hybrid.pid ] && kill \$(cat $D/mc5_hybrid.pid) 2>/dev/null || true; killall mc5_hybrid 2>/dev/null || true; rm -f $D/mc5_hybrid.pid $D/supervisor.pid"
    echo "[mc5ctl] Stopped (auto-start paused via $D/disabled)"
    ;;
  restart)
    su_cmd "rm -f $D/disabled; [ -f $D/mc5_hybrid.pid ] && kill \$(cat $D/mc5_hybrid.pid) 2>/dev/null || true; [ -f $D/supervisor.pid ] && kill \$(cat $D/supervisor.pid) 2>/dev/null || true; killall mc5_hybrid 2>/dev/null || true; rm -f $D/mc5_hybrid.pid $D/supervisor.pid; sleep 1; sh $SVC"
    sleep 5
    "$0" status
    ;;
  enable)
    su_cmd "rm -f $D/disabled && sh $SVC"
    echo "[mc5ctl] Boot auto-start enabled"
    ;;
  disable)
    "$0" stop
    ;;
  status)
    su_cmd "
      if [ -f $D/mc5_hybrid.pid ] && kill -0 \$(cat $D/mc5_hybrid.pid) 2>/dev/null; then
        P=\$(cat $D/mc5_hybrid.pid)
        RSS=\$(grep ^VmRSS: /proc/\$P/status | tr -s \" \t\" \" \" | cut -d\" \" -f2)
        AFF=\$(grep ^Cpus_allowed_list: /proc/\$P/status | tr -s \" \t\" \" \" | cut -d\" \" -f2)
        echo \"[mc5ctl] RUNNING pid=\$P VmRSS=\$((RSS/1024))MB cpus=\$AFF\"
      else
        echo '[mc5ctl] STOPPED'
      fi
      [ -f $D/disabled ] && echo '[mc5ctl] boot auto-start: DISABLED' || echo '[mc5ctl] boot auto-start: ENABLED'
    "
    curl -sS --max-time 2 "http://127.0.0.1:${PORT}/health" 2>/dev/null && echo "" || echo "[mc5ctl] HTTP health check not reachable on 127.0.0.1:${PORT}"
    ;;
  logs)
    su_cmd "tail -n 50 $D/mc5_server.log 2>/dev/null || echo 'no logs yet'"
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs|enable|disable}"
    exit 1
    ;;
esac
