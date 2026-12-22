#!/usr/bin/env sh
# FORGE installer - zero third-party dependencies.
# Needs only Python 3.9+ and (for actual inference) Ollama.
set -u

echo "FORGE installer"
echo "---------------"

command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found. Install Python 3.9+ first."; exit 1; }
PYV=$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])')
python3 -c 'import sys;raise SystemExit(0 if sys.version_info>=(3,9) else 1)' || {
  echo "ERROR: Python 3.9+ required, found $PYV."; exit 1; }
echo "python3:  $PYV"

if command -v ollama >/dev/null 2>&1; then
  echo "ollama:   found"
else
  echo "ollama:   NOT found -> install from https://ollama.com/download"
fi

# Install into a private venv. Modern Python (Homebrew, Debian, Ubuntu 24.04+)
# refuses a bare 'pip install' into the system environment (PEP 668), and
# overriding that can break the user's Python. A venv is always safe.
TARGET="${FORGE_PREFIX:-$HOME/.forge/venv}"
echo "installing into: $TARGET"

python3 -m venv "$TARGET" 2>/dev/null || {
  echo "ERROR: could not create a venv. On Debian/Ubuntu install python3-venv."
  exit 1
}

"$TARGET/bin/python" -m pip install --quiet --upgrade pip >/dev/null 2>&1 || true
if ! "$TARGET/bin/python" -m pip install --quiet . ; then
  echo "ERROR: pip install failed inside the venv."
  exit 1
fi

BIN="$TARGET/bin/forge"
if [ -x "$BIN" ]; then
  echo "installed: $BIN"
  case ":$PATH:" in
    *":$TARGET/bin:"*) ;;
    *) echo "add to PATH:  export PATH=\"$TARGET/bin:\$PATH\"" ;;
  esac
fi

cat <<'MSG'

Next steps:
  1. ollama pull qwen3-coder:30b        (or reuse any model you already have)
  2. export OLLAMA_HOST=http://127.0.0.1:11434
  3. forge ask "Compute 4839201 x 7654 exactly."
  4. forge serve                        (local web UI at http://127.0.0.1:11500)

Nothing leaves your machine. No API key. No account. MIT licensed.
MSG
