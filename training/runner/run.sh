#!/bin/bash
# Queue runner for the Zap temporary job.
# Every *.sh dropped into /job/work/queue/ is launched in the background (tasks may run in parallel;
# a task that needs ordering waits on another task's /job/work/state/NAME.exit file itself).
# /job/work/queue/STOP  -> stop launching, wait for running tasks, exit.
set -u
Q=/job/work/queue; S=/job/work/state; L=/job/logs/tasks
mkdir -p "$Q" "$S" "$L"
echo "$(date -Is) runner up"
declare -A PIDS
while true; do
  for f in $(ls "$Q"/*.sh 2>/dev/null | sort); do
    name=$(basename "$f" .sh)
    mv "$f" "$S/$name.sh"
    ( bash "$S/$name.sh" > "$L/$name.log" 2>&1; echo $? > "$S/$name.exit" ) &
    PIDS[$name]=$!
    echo "$(date -Is) launched $name pid ${PIDS[$name]}"
  done
  for name in "${!PIDS[@]}"; do
    if ! kill -0 "${PIDS[$name]}" 2>/dev/null; then
      echo "$(date -Is) finished $name exit $(cat "$S/$name.exit" 2>/dev/null)"
      unset "PIDS[$name]"
    fi
  done
  if [ -f "$Q/STOP" ] && [ ${#PIDS[@]} -eq 0 ]; then echo "$(date -Is) STOP"; break; fi
  sleep 5
done
