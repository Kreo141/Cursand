# Implementation Task List: `Cursand`

Source plan: [plan.md](file:///home/ako/Personal/DevEnv/Projects/BigProject/Cursand/tasks/plan.md)

---

## Phase 1: MVP Tracking, Movement, and Clicks

### Task 1: Project scaffold, TOML config, and CLI flags
**Description:** Initialize the Rust Cargo project with core dependencies, default TOML configuration (`config.default.toml`), structured `tracing` logging, and `clap` CLI flags (`--camera`, `--config`, `--debug`, `--stats`, `--dry-run`).

**Acceptance criteria:**
- [x] `Cargo.toml` defines project metadata and initial crates (`clap`, `serde`, `toml`, `tracing`, `tracing-subscriber`).
- [x] `config.default.toml` and `src/config.rs` load, validate, and override camera index, active box bounds, smoothing parameters, monitor selection, and hotkey chords.
- [x] `--dry-run` mode is wired into config so pointer events can be logged without moving the OS cursor.

**Verification:**
- [x] Tests pass: `cargo test --lib config`
- [x] Build succeeds: `cargo check`
- [x] Manual check: `cargo run -- --help` prints all expected CLI flags cleanly.

**Dependencies:** None

**Files likely touched:**
- `Cargo.toml`
- `config.default.toml`
- `src/config.rs`
- `src/main.rs`

**Estimated scope:** Small

---

### Task 2: Cross-platform camera capture (`nokhwa`) and latest-frame mailbox
**Description:** Define a `CameraSource` trait and implement webcam capture using `nokhwa` (Media Foundation on Windows) and a direct V4L2 MMAP shim (`v4l2_shim.c` + `v4l2_backend.rs` on Linux X11) feeding a single-slot, drop-oldest mailbox on a dedicated capture thread.

**Acceptance criteria:**
- [x] `CameraSource` captures `640x480` (or configured resolution) RGB24 frames tagged with monotonic `Instant` timestamps.
- [x] The single-slot mailbox overwrites unread frames instead of queuing, keeping buffer lag at zero.
- [x] Capture thread shuts down cleanly when the stop atomic flag is set.

**Verification:**
- [x] Tests pass: `cargo test --lib camera` (verifies drop-oldest mailbox semantics)
- [x] Build succeeds: `cargo check`
- [ ] Manual check: Run a 10-second capture smoke check confirming `>= 30 FPS` and flat memory usage.

**Dependencies:** Task 1

**Files likely touched:**
- `src/camera/mod.rs`
- `src/camera/v4l2_backend.rs`
- `src/camera/v4l2_shim.c`
- `src/camera/nokhwa_backend.rs`
- `src/main.rs`

**Estimated scope:** Small

---

### Task 3: Two-stage ONNX hand tracker (`ort`)
**Description:** Implement the MediaPipe two-stage hand tracking pipeline in Rust using `ort` v2: SSD palm detection (`palm_detection_mediapipe_2023feb.onnx`) with anchor decoding and NMS for acquisition, rotated affine ROI crop/back-projection (`roi.rs`), and 21-point hand landmark regression (`handpose_estimation_mediapipe_2023feb.onnx`) for steady-state tracking.

**Acceptance criteria:**
- [x] `HandTracker` runs in Acquire mode when no hand is locked and switches to Track mode (landmark model only) once a hand is acquired.
- [x] Rotated ROI cropping and coordinate back-projection return accurate full-frame normalized `(x, y, z)` landmarks and presence score.
- [x] Inference outputs deterministic landmarks on static test hand inputs.

**Verification:**
- [x] Tests pass: `cargo test --lib vision` (anchor decode, NMS, ROI round-trip math)
- [x] Build succeeds: `cargo check`
- [ ] Manual check: Run `--dry-run` against live webcam with a hand in frame and verify 21 landmarks update at `>= 30 FPS` on CPU.

**Dependencies:** Task 2

**Files likely touched:**
- `Cargo.toml`
- `src/vision/mod.rs`
- `src/vision/palm_detector.rs`
- `src/vision/landmark_model.rs`
- `src/vision/roi.rs`

**Estimated scope:** Medium

---

### Task 4: Basic X11/Windows pointer backend (`enigo`) and safety shortcuts
**Description:** Define `PointerBackend` and implement `EnigoBackend` for Windows (`SendInput`) and Linux X11 (`x11rb`). Wire basic open-palm cursor movement, index/middle clicks, and safety shortcuts (`Ctrl+Alt+P` pause/resume, `Ctrl+Alt+Q` quit via `global-hotkey`, plus focused `Esc`/`q`), guaranteeing any held mouse button is released on pause or exit.

**Acceptance criteria:**
- [x] `PointerBackend` supports absolute cursor moves, `LeftDown`, `LeftUp`, `RightClick`, and `release_all()` safety guard.
- [x] `Ctrl+Alt+P` toggles pause/resume from any app; `Ctrl+Alt+Q` and focused `Esc`/`q` stop the app immediately.
- [x] `--dry-run` logs intended pointer actions without injecting OS events.

**Verification:**
- [x] Tests pass: `cargo test --lib input`
- [x] Build succeeds: `cargo check`
- [ ] Manual check: Move cursor with open palm, click UI buttons via index/middle pinch, and confirm `Ctrl+Alt+P` / `Ctrl+Alt+Q` / `Esc` halt cursor control immediately.

**Dependencies:** Task 3

**Files likely touched:**
- `Cargo.toml`
- `src/input/mod.rs`
- `src/input/enigo_backend.rs`
- `src/hotkey.rs`
- `src/main.rs`

**Estimated scope:** Medium

---

### Checkpoint 1: MVP Tracking & Clicks
- [x] `cargo check` and Phase 1 unit tests pass cleanly
- [ ] Live webcam tracks one hand at `>= 30 FPS` on CPU
- [ ] Open palm moves cursor, index/middle pinches trigger left/right clicks, and safety shortcuts stop control immediately

---

## Phase 2: Accuracy, Smoothing, Drag-and-Drop, and Edge Cases

### Task 5: Scale-invariant features and full gesture FSM
**Description:** Implement aspect-corrected feature extraction (`features.rs`) with rigid palm scale $S$, rigid palm centroid anchor $P_{\text{cursor}}$, and wrist-distance finger extension ratios. Build the full `GestureFsm` (`gesture_fsm.rs`) supporting open-palm move, closed-fist pause (`80 ms` enter / `60 ms` exit), index-pinch click-lock breakaway (`> 12 px` or `> 6 px` after `180 ms`) for drift-free click vs. `DragActive`, middle-pinch right click, hysteresis, and cooldowns.

**Acceptance criteria:**
- [x] Pinch distances and finger extension ratios are invariant to hand distance from the camera and webcam aspect ratio.
- [x] Closing an open palm into `PausedByFist` does not emit false left or right clicks and releases any active drag.
- [x] Releasing an index pinch within the breakaway zone emits a click without cursor drift; moving past breakaway transitions smoothly to `DragActive`.

**Verification:**
- [x] Tests pass: `cargo test --test gesture_fsm_tests`
- [x] Build succeeds: `cargo check`
- [ ] Manual check: Perform rapid single clicks, double clicks, drag-and-drop of a window/file, and closed-fist pauses without false clicks.

**Dependencies:** Task 4

**Files likely touched:**
- `src/control/mod.rs`
- `src/control/features.rs`
- `src/control/gesture_fsm.rs`
- `tests/gesture_fsm_tests.rs`

**Estimated scope:** Medium

---

### Task 6: Aspect-matched active box mapper, multi-monitor bounds, and One Euro Filter
**Description:** Implement X-mirrored inner active box mapping (`mapper.rs`) matched to the target monitor's aspect ratio (`x11rb` RandR on Linux X11, `display-info` on Windows; supporting primary monitor, monitor index, or `"all"` virtual desktop). Implement the One Euro Filter (`one_euro.rs`) with `min_cutoff = 1.2 Hz`, `beta = 2.5`, `d_cutoff = 1.0 Hz`, `~1.5 px` post-filter deadzone, and filter reset on resume from pause/hand loss.

**Acceptance criteria:**
- [x] All four corners of the target monitor are comfortably reachable inside the default inner camera box (`x in [0.18, 0.82]`, `y in [0.15, 0.78]`).
- [x] One Euro Filter eliminates stationary hover jitter while preserving responsive fast cursor sweeps.
- [x] Resuming tracking after `NoHand` or `Paused` resets filter state so the cursor does not drift from its previous position.

**Verification:**
- [x] Tests pass: `cargo test --test smoothing_tests`
- [x] Build succeeds: `cargo check`
- [ ] Manual check: Hold hand steady over a small UI button (zero visible jitter), sweep rapidly corner-to-corner, and test multi-monitor target selection.

**Dependencies:** Task 5

**Files likely touched:**
- `Cargo.toml`
- `src/control/mapper.rs`
- `src/control/one_euro.rs`
- `tests/smoothing_tests.rs`

**Estimated scope:** Medium

---

### Task 7: Edge-case hardening (lighting, frame exit, multi-hand, safety release)
**Description:** Add a 2–3 frame low-confidence grace window (`< 0.50`, `~90 ms`) for dim lighting/blur, soft outer frame boundary pause (`[0.03, 0.97]`), low-luma detection warnings, deterministic multi-hand selection during Acquire mode (handedness + scale $S$ + nearest last position), and end-to-end verification of `LeftUp` safety release on every pause/loss path.

**Acceptance criteria:**
- [x] Brief 1-frame landmark flicker in dim lighting does not drop an active drag.
- [x] Leaving the frame mid-drag immediately pauses movement and emits `LeftUp` (no stuck mouse button).
- [x] A second hand entering the frame while tracking stays ignored; in Acquire mode, selection is deterministic.

**Verification:**
- [x] Tests pass: `cargo test`
- [x] Build succeeds: `cargo check`
- [ ] Manual check: Verify hand leaving frame mid-drag, second hand entering frame, and dim-light tracking behavior.

**Dependencies:** Task 6

**Files likely touched:**
- `src/vision/mod.rs`
- `src/vision/palm_detector.rs`
- `src/control/gesture_fsm.rs`
- `src/main.rs`

**Estimated scope:** Small

---

### Checkpoint 2: Accuracy, Drag-and-Drop & Stability
- [x] All unit and integration tests (`cargo test`) pass
- [ ] Stationary cursor shows no visible jitter; clicks land accurately without pinch drift
- [ ] Index-pinch drag-and-drop, closed-fist pause, multi-monitor bounds, and safety button releases work reliably

---

## Phase 3: Debug Overlay, Performance Tuning, and Packaging

### Task 8: Optional `--debug` overlay (`minifb`)
**Description:** Build a lightweight CPU-rendered debug window using `minifb` active only when `--debug` is passed. Render the mirrored webcam feed, inner active box rectangle, 21 hand landmarks, palm centroid anchor, live pinch/fist ratios, current FSM state, low-light warning, and FPS/latency readout, with `Esc`/`q` window focus exit.

**Acceptance criteria:**
- [x] `--debug` opens a smooth preview window showing live landmarks, active box, FSM state, and telemetry.
- [x] Pressing `Esc` or `q` in the debug window exits safely and releases any held buttons.
- [x] Running without `--debug` allocates zero `minifb` buffers or window resources.

**Verification:**
- [x] Build succeeds: `cargo check`
- [ ] Manual check: Launch with `--debug` to visually verify active box alignment and gesture thresholds; launch without `--debug` to confirm headless operation.

**Dependencies:** Task 7

**Files likely touched:**
- `Cargo.toml`
- `src/overlay.rs`
- `src/hotkey.rs`
- `src/main.rs`

**Estimated scope:** Medium

---

### Task 9: Zero-allocation hot loop, `--stats` telemetry, and offline replay benchmark
**Description:** Eliminate per-frame heap allocations in image preprocessing and tensor construction, add the 5-stage ring-buffer telemetry reporter (`--stats`), tune `ort` `intra_threads` (`2` default), and add an offline JSONL landmark replay test/benchmark to measure FSM/smoothing latency deterministically.

**Acceptance criteria:**
- [x] Hot loop reuses pre-allocated RGB and ONNX input tensor buffers across frames.
- [x] `--stats` prints rolling FPS, dropped frames, palm-detector %, and p50/p95 stage and end-to-end latency every 2 seconds.
- [ ] 60-second active tracking run meets targets: `>= 30 FPS`, `< 35 ms` p95 latency, `< 80 MB` RSS in headless mode.

**Verification:**
- [x] Tests pass: `cargo test --release`
- [x] Build succeeds: `cargo build --release`
- [ ] Manual check: Profile 60s active session with `--stats` + `pidstat` (Linux X11) and Task Manager/PerfMon (Windows).

**Dependencies:** Task 8

**Files likely touched:**
- `src/metrics.rs`
- `src/vision/palm_detector.rs`
- `src/vision/landmark_model.rs`
- `src/main.rs`
- `tests/gesture_fsm_tests.rs`

**Estimated scope:** Medium

---

### Task 10: Model setup script and Windows + Linux X11 documentation
**Description:** Add a model download and SHA-256 verification script for `palm_detection_lite.onnx` and `hand_landmark_lite.onnx`, and write `README.md` covering Windows and Linux X11 prerequisites, build/run instructions, safety shortcuts, and config tuning tips.

**Acceptance criteria:**
- [x] Model fetch script downloads both ONNX files into `models/` and verifies SHA-256 checksums.
- [x] `README.md` documents exact build steps, Linux X11/V4L2 dependencies, Windows camera permissions, CLI flags, and `config.default.toml` tuning.
- [ ] Clean release build and smoke test succeed on both Windows and Linux X11.

**Verification:**
- [x] Build succeeds: `cargo build --release`
- [ ] Manual check: Follow `README.md` from a clean directory on Windows and Linux X11 to confirm setup and run steps work end-to-end.

**Dependencies:** Task 9

**Files likely touched:**
- `scripts/fetch_models.sh`
- `README.md`
- `config.default.toml`

**Estimated scope:** Small

---

### Checkpoint 3: Release Ready
- [x] All tests pass in `--release` mode
- [ ] Performance targets (`>= 30 FPS`, `< 35 ms` p95 latency, `< 80 MB` RSS) verified on CPU
- [ ] Windows and Linux X11 builds and documentation verified
