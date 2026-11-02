#!/bin/bash
# Pause heavy jobs (SIGSTOP) and the CARLA container (docker pause) when hot; resume when cooled.
# Uses a 60 s mean of the CPU package temperature (it spikes 50 <-> 100 C within seconds).
# Pause if CPU mean >= 92 C or GPU >= 82 C; resume after >= 180 s paused and CPU mean <= 75 C and GPU <= 74 C.
# While an MDrive run (run_custom_eval) is active, pausing would crash it (CARLA client timeouts), so instead:
# if the CPU mean stays >= 97 C (or GPU >= 85 C) for 3 min, stop that run and CARLA.
# Start: setsid nohup bash results/idc_bench/thermal_guard.sh >> results/idc_bench/thermal_guard.log 2>&1 < /dev/null &
PAT='run_bench_heal[.]py|run_bench[.]py|closed_loop[.]py|idc_bench/generate[.]py|analyze_rq12|label_bench[.]py|compute_visibility[.]py|pcd_to_binary[.]py'
CPU_T=$(for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = coretemp ] && echo $h/temp1_input; done | head -1)
paused=0; since=0; hot=0; hist=()
while true; do
  hist+=($(( $(cat $CPU_T) / 1000 ))); [ ${#hist[@]} -gt 12 ] && hist=("${hist[@]:1}")
  s=0; for t in "${hist[@]}"; do s=$((s + t)); done; cpu=$((s / ${#hist[@]}))
  gpu=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2>/dev/null || echo 0)
  now=$(date +%s)
  m1=$(pgrep -f "run_custom_eval[.]py")
  if [ -n "$m1" ]; then
    if [ $paused = 1 ]; then
      docker unpause carla912 >/dev/null 2>&1; paused=0; echo "$(date +%T) UNPAUSE for M1 run"
    fi
    if [ ${#hist[@]} -ge 12 ] && { [ $cpu -ge 97 ] || [ $gpu -ge 85 ]; }; then hot=$((hot + 5)); else hot=0; fi
    if [ $hot -ge 180 ]; then
      kill $m1 2>/dev/null; docker stop carla912 >/dev/null 2>&1
      echo "$(date +%T) M1 STOPPED (too hot 3 min) cpu60=$cpu gpu=$gpu pids=$(echo $m1)"; hot=0
    fi
    sleep 5; continue
  fi
  pids=$(pgrep -f "$PAT" | grep -v "^$$\$")
  if [ $paused = 0 ] && [ ${#hist[@]} -ge 12 ] && { [ $cpu -ge 92 ] || [ $gpu -ge 82 ]; }; then
    [ -n "$pids" ] && kill -STOP $pids 2>/dev/null
    docker pause carla912 >/dev/null 2>&1
    paused=1; since=$now; echo "$(date +%T) PAUSE cpu60=$cpu gpu=$gpu pids=$(echo $pids)"
  elif [ $paused = 1 ] && [ $((now - since)) -ge 180 ] && [ $cpu -le 75 ] && [ $gpu -le 74 ]; then
    docker unpause carla912 >/dev/null 2>&1
    [ -n "$pids" ] && kill -CONT $pids 2>/dev/null
    paused=0; echo "$(date +%T) RESUME cpu60=$cpu gpu=$gpu after $((now - since)) s"
  elif [ $paused = 1 ]; then
    [ -n "$pids" ] && kill -STOP $pids 2>/dev/null   # catch jobs started while paused
  fi
  sleep 5
done
