# Cursand

Cursand is a lightweight Rust desktop application that tracks your hand through a webcam on CPU and controls the OS mouse cursor with low latency. It targets **Windows** and **Linux X11**.

---

## Gesture Controls

| Gesture | Action | Notes |
| :--- | :--- | :--- |
| **Open palm** | Move cursor | Tracks the rigid palm centroid `(L0 + L5 + L9 + L17) / 4` inside the active camera box. |
| **Index finger + thumb pinch** | Left click / Drag-and-drop | Emits `LeftDown` on pinch. Releasing inside the breakaway zone clicks without drift; moving past `drag_breakaway_px` drags until release. |
| **Middle finger + thumb pinch** | Right click | Emits one `RightClick` on pinch and waits for release before re-arming. |
| **Closed fist** | Pause cursor | Curled 4-finger fist (`80 ms` confirm) pauses movement and releases any held mouse button. |
| **Safety shortcuts** | Pause or exit | Global `Ctrl+Alt+P` toggles pause; global `Ctrl+Alt+Q`, focused `Esc`, focused `q`, or `Ctrl+C` exits immediately and releases held buttons. |

---

## Prerequisites

### Linux (X11)
- Rust toolchain (`rustc` and `cargo`) and `gcc` / `build-essential`.
- X11, RandR, XKB, and optional `--debug` overlay libraries (Ubuntu/Debian example):
  ```bash
  sudo apt update
  sudo apt install build-essential pkg-config curl libx11-dev libxtst-dev libxrandr-dev libxkbcommon-dev libwayland-dev
  ```
- Webcam access (your user should belong to the `video` group if `/dev/video0` requires it).

### Windows
- Rust toolchain (`rustup` with MSVC target) and Visual Studio C++ Build Tools.
- Enable camera access in **Settings -> Privacy & security -> Camera -> Let desktop apps access your camera**.

---

## Setup and Running

1. Download and verify the MediaPipe ONNX models into `models/`:
   ```bash
   chmod +x scripts/fetch_models.sh
   ./scripts/fetch_models.sh
   ```
2. Build in release mode:
   ```bash
   cargo build --release
   ```
3. Run live cursor control:
   ```bash
   cargo run --release -- --stats
   ```
4. Optional visual tuning overlay (`--debug`):
   ```bash
   cargo run --release -- --debug --stats
   ```

### CLI Flags
- `--camera <INDEX>`: Override webcam index (default `0`).
- `--config <PATH>`: Load a custom TOML config file instead of `config.default.toml`.
- `--debug`: Open the lightweight `minifb` preview window with active box, 21 landmarks, palm anchor, pinch ratios, FSM state, and FPS/p95 HUD.
- `--stats`: Print rolling FPS, dropped frames, palm-detector %, and 5-stage p50/p95 latencies every 2 seconds.
- `--dry-run`: Run the full vision and gesture pipeline without moving or clicking the OS mouse.
- `--max-frames <N>`: Stop cleanly after `N` frames (for automated smoke runs).

---

## Configuration Tuning (`config.default.toml`)

- **Reach & Sensitivity:** Adjust `control.active_box` (`[x1, y1, x2, y2]`) to shrink or expand the comfortable inner camera region mapped to your monitor.
- **Multi-Monitor:** Set `control.monitor` to `"primary"`, `"all"` (spanning virtual desktop), or a zero-based monitor index (`"0"`, `"1"`, ...).
- **Jitter vs. Responsiveness:** Lower `control.one_euro_min_cutoff` (e.g., `0.9`) for steadier hover; raise `control.one_euro_beta` (e.g., `3.5`) for faster sweep response; adjust `control.deadzone_px` (`1.5` default).
- **Click & Drag Feel:** Tune `control.pinch_enter_ratio` (`0.28`), `control.pinch_exit_ratio` (`0.38`), `control.drag_breakaway_px` (`12.0`), and `control.drag_hold_breakaway_px` (`6.0`).
- **Handedness & Low Light:** Set `control.preferred_hand` (`"any"`, `"right"`, or `"left"`) and `models.grace_frames` (`2` default).

---

## Performance Profiling

Run headless release telemetry with OS CPU and RSS memory measurement:

- **Linux (X11):**
  ```bash
  ./target/release/cursand --stats &
  pidstat -u -r -p $! 1
  ```
- **Windows:** Run `target\release\cursand.exe --stats` and monitor CPU% and Working Set (Memory) in Task Manager or Resource Monitor.
- **Offline FSM & Smoothing Benchmark:**
  ```bash
  cargo test --release --test gesture_fsm_tests
  ```
