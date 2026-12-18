#!/usr/bin/env bash
# lens-redact v6.0 installer (idempotent). Linux.
set -euo pipefail

REPO_URL="${LENS_REDACT_REPO:-https://github.com/demostheneslld/lens-redact.git}"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
BIN_DIR="${LENS_REDACT_BIN:-$HOME/tools/bin}"

say() { printf '[lens-redact] %s\n' "$*"; }
die() { printf '[lens-redact] ERROR: %s\n' "$*" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. Locate or create the install root.
if [ -n "${LENS_REDACT_HOME:-}" ]; then
  ROOT="$LENS_REDACT_HOME"
elif [ -f "$SCRIPT_DIR/Cargo.toml" ] && [ -f "$SCRIPT_DIR/src/main.rs" ]; then
  ROOT="$SCRIPT_DIR"
else
  ROOT="$HOME/tools/lens-redact"
fi
mkdir -p "$ROOT"

if [ "$SCRIPT_DIR" != "$(cd "$ROOT" && pwd)" ]; then
  if [ -d "$ROOT/.git" ]; then
    say "Updating existing checkout at $ROOT"
    git -C "$ROOT" pull --ff-only
  elif [ -f "$ROOT/Cargo.toml" ]; then
    say "Using existing sources at $ROOT"
  else
    command -v git >/dev/null 2>&1 || die "git is required to clone $REPO_URL"
    say "Cloning $REPO_URL into $ROOT"
    git clone --depth 1 "$REPO_URL" "$ROOT"
  fi
fi
cd "$ROOT"
export LENS_REDACT_HOME="$ROOT"

# 2. System dependencies.
missing=()
for c in ffmpeg ffprobe python3 git; do command -v "$c" >/dev/null 2>&1 || missing+=("$c"); done
if [ "${#missing[@]}" -gt 0 ]; then
  if command -v apt-get >/dev/null 2>&1 && [ "$(id -u)" = "0" -o -n "$(command -v sudo)" ]; then
    SUDO=""; [ "$(id -u)" = "0" ] || SUDO="sudo"
    say "Installing missing packages: ${missing[*]}"
    $SUDO apt-get update -qq && $SUDO apt-get install -y -qq "${missing[@]}" || true
  fi
  for c in "${missing[@]}"; do command -v "$c" >/dev/null 2>&1 || die "$c is missing. Install it (e.g. apt-get install ffmpeg python3 git) and re-run ./install.sh"; done
fi
python3 -m venv --help >/dev/null 2>&1 || die "python3 venv module missing. Install python3-venv and re-run."

[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
if ! command -v cargo >/dev/null 2>&1; then
  if command -v curl >/dev/null 2>&1; then
    say "cargo not found; installing Rust via rustup"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    . "$HOME/.cargo/env"
  fi
  command -v cargo >/dev/null 2>&1 || die "cargo is missing. Install Rust from https://rustup.rs and re-run ./install.sh"
fi

# 3. Build the Rust engine.
say "Building lens-redact (cargo build --release)"
cargo build --release
BUILT="$ROOT/target/release/lens-redact"

# 4. Python environment for MediaPipe tracking.
if [ ! -x "$ROOT/pyvenv/bin/python" ]; then
  say "Creating Python venv at $ROOT/pyvenv"
  python3 -m venv "$ROOT/pyvenv"
fi
if ! "$ROOT/pyvenv/bin/python" -c "import mediapipe, cv2, numpy" >/dev/null 2>&1; then
  say "Installing mediapipe, opencv-python-headless, numpy"
  "$ROOT/pyvenv/bin/python" -m pip install -q --upgrade pip
  "$ROOT/pyvenv/bin/python" -m pip install -q mediapipe opencv-python-headless numpy
fi

# 5. MediaPipe FaceLandmarker model (Google, Apache-2.0).
mkdir -p "$ROOT/models"
if [ ! -s "$ROOT/models/face_landmarker.task" ]; then
  say "Downloading FaceLandmarker model"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$MODEL_URL" -o "$ROOT/models/face_landmarker.task"
  else
    python3 -c "import urllib.request,sys; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$MODEL_URL" "$ROOT/models/face_landmarker.task"
  fi
fi

# 6. Install commands.
mkdir -p "$BIN_DIR"
install -m 755 "$BUILT" "$BIN_DIR/lens-redact"
chmod +x "$ROOT/scripts/lens-redact-track.py" "$ROOT/scripts/lens-redact-run"
# Symlink (not copy) the scripts so they resolve their repo root, venv, and model via their real path.
ln -sfn "$ROOT/scripts/lens-redact-track.py" "$BIN_DIR/lens-redact-track.py"
ln -sfn "$ROOT/scripts/lens-redact-run" "$BIN_DIR/lens-redact-run"

case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *)
    mkdir -p "$HOME/.local/bin"
    for f in lens-redact lens-redact-track.py lens-redact-run; do ln -sfn "$BIN_DIR/$f" "$HOME/.local/bin/$f"; done
    say "$BIN_DIR is not on PATH; linked commands into $HOME/.local/bin (add it to PATH if needed)"
    ;;
esac

say "Installed to $BIN_DIR"
LENS_REDACT_HOME="$ROOT" "$BIN_DIR/lens-redact" --version
say "Try: lens-redact-run input.mp4 --outdir out   (preview)   |   lens-redact-run --update   (update)"
