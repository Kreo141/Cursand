#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${ROOT_DIR}/models"

PALM_FILE="palm_detection_mediapipe_2023feb.onnx"
PALM_URL="https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/${PALM_FILE}"
PALM_SHA256="78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"

HAND_FILE="handpose_estimation_mediapipe_2023feb.onnx"
HAND_URL="https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/${HAND_FILE}"
HAND_SHA256="db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c"

sha256_of() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print $1}'
  else
    echo "error: neither sha256sum nor shasum is installed" >&2
    exit 1
  fi
}

fetch_and_verify() {
  local name="$1"
  local url="$2"
  local expected="$3"
  local dest="${MODELS_DIR}/${name}"

  if [[ -f "$dest" ]]; then
    local actual
    actual="$(sha256_of "$dest")"
    if [[ "$actual" == "$expected" ]]; then
      echo "OK: ${name} already present and verified"
      return 0
    fi
    echo "Checksum mismatch for existing ${name}; re-downloading..."
  fi

  echo "Downloading ${name}..."
  curl -fsSL -o "${dest}.tmp" "$url"
  local downloaded_sha
  downloaded_sha="$(sha256_of "${dest}.tmp")"
  if [[ "$downloaded_sha" != "$expected" ]]; then
    rm -f "${dest}.tmp"
    echo "error: SHA-256 mismatch for ${name} (expected ${expected}, got ${downloaded_sha})" >&2
    exit 1
  fi
  mv "${dest}.tmp" "$dest"
  echo "OK: ${name} downloaded and verified (${downloaded_sha})"
}

mkdir -p "$MODELS_DIR"
fetch_and_verify "$PALM_FILE" "$PALM_URL" "$PALM_SHA256"
fetch_and_verify "$HAND_FILE" "$HAND_URL" "$HAND_SHA256"
