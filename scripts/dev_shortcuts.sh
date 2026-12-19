#!/usr/bin/env bash
# FlexPilot developer shortcuts. Source this file from ~/.bashrc (do not execute it):
#   [ -f ~/flexpilot/scripts/dev_shortcuts.sh ] && source ~/flexpilot/scripts/dev_shortcuts.sh
#
#   fpdash     start the Streamlit live viewer (port 8502) and TensorBoard (port 6006) in the
#              background (each only if its port is free) and open both in the Windows browser
#   fpstop     stop both
#   fprestart  fpstop + fpdash (needed after code changes: Streamlit keeps old code in memory)
#   fpcode     open the project in VS Code
#   fpclaude   start Claude Code in the project
#
# Logs: /tmp/fp_streamlit.log and /tmp/fp_tensorboard.log

FP_DIR="$HOME/flexpilot"
FP_VIEWER_PORT=8502
FP_TB_PORT=6006

# True if something already listens on TCP port $1.
_fp_port_busy() {
  ss -ltn | grep -q ":$1 "
}

fpdash() {
  cd "$FP_DIR" || return
  if ! _fp_port_busy "$FP_VIEWER_PORT"; then
    nohup uv run streamlit run app/live_sim.py --server.headless true --server.port "$FP_VIEWER_PORT" \
      > /tmp/fp_streamlit.log 2>&1 &
  fi
  if ! _fp_port_busy "$FP_TB_PORT"; then
    nohup uv run tensorboard --logdir results/runs --port "$FP_TB_PORT" > /tmp/fp_tensorboard.log 2>&1 &
  fi
  sleep 5  # give both servers time to bind their ports before the browser opens
  explorer.exe "http://localhost:$FP_VIEWER_PORT" 2>/dev/null
  explorer.exe "http://localhost:$FP_TB_PORT" 2>/dev/null
  echo "Viewer: http://localhost:$FP_VIEWER_PORT   TensorBoard: http://localhost:$FP_TB_PORT"
}

fpstop() {
  pkill -f "streamlit run app/live_sim.py"
  pkill -f "tensorboard --logdir results/runs"
  echo "FlexPilot dashboards stopped."
}

fprestart() {
  fpstop
  sleep 2
  fpdash
}

fpcode() { code "$FP_DIR"; }

fpclaude() { cd "$FP_DIR" && claude; }
