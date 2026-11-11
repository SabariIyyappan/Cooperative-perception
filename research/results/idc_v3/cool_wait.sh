#!/bin/bash
# Source this file: cool_wait blocks until the 60 s mean CPU package temperature is <= COOL_RESUME (default 78 C)
# whenever it is >= COOL_START (default 90 C). It is called only between scenes, so a running CARLA client is never
# paused (v2 pitfall).
COOL_START=${COOL_START:-90}; COOL_RESUME=${COOL_RESUME:-78}
_cpu_t() { for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = coretemp ] && cat $h/temp1_input && return; done; }
_mean60() { local s=0; for i in $(seq 12); do s=$((s + $(_cpu_t) / 1000)); sleep 5; done; echo $((s / 12)); }
cool_wait() {
  local m; m=$(_mean60)
  if [ $m -ge $COOL_START ]; then
    echo "$(date +%T) cool_wait: cpu60=$m, waiting (CARLA paused; no client is connected between scenes)"
    docker pause carla912 >/dev/null 2>&1
    local t0=$(date +%s); while [ $m -gt $COOL_RESUME ] && [ $(( $(date +%s) - t0 )) -lt 600 ]; do m=$(_mean60); done
    docker unpause carla912 >/dev/null 2>&1
    echo "$(date +%T) cool_wait: resumed at cpu60=$m"
  fi
}
carla_up() {
  if ! docker ps --filter name=carla912 --format '{{.Status}}' | grep -q Up; then
    docker run -d --rm --name carla912 --gpus all --net=host carlasim/carla:0.9.12 /bin/bash ./CarlaUE4.sh \
      -RenderOffScreen -nosound -carla-rpc-port=2000 >/dev/null; sleep 45
  fi
}
