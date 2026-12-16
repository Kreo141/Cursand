# Implementation Plan: Real-Time Camera Hand Cursor Controller (`Cursand`)

## 1. Overview & Locked Decisions

`Cursand` is a lightweight desktop application in Rust for Windows and Linux X11. It reads webcam frames, tracks one hand in real time on a standard CPU, and translates hand poses into low-latency OS cursor movement and mouse clicks.

### Confirmed Decisions
- **Gesture mapping (Option B):**
  - **Open palm:** Move the mouse cursor.
  - **Closed fist (all 4 non-thumb fingers curled):** Pause cursor movement immediately and release any held mouse button. Resume movement when the palm opens.
  - **Index finger + thumb pinch:** Left click and drag-and-drop. Emits `LeftDown` on pinch entry with a **click-lock breakaway zone** (suppresses cursor motion until the palm centroid moves `> 12 px` immediately, or `> 6 px` after `180 ms`). Releasing before breakaway completes a drift-free single click (`LeftUp`). Moving past breakaway enters `DragActive` until pinch release (`LeftUp`).
  - **Middle finger + thumb pinch:** Single right click on entry. Requires pinch release before re-arming.
- **Target OS & display server:** Windows and Linux **X11** only. Wayland, `uinput`, and `libei` backends are excluded from Phases 1–3. The `PointerBackend` trait remains clean so other backends can be added later.
- **Safety shortcuts:**
  - Global background chords: `Ctrl+Alt+P` (toggle pause/resume) and `Ctrl+Alt+Q` (immediate exit) via `global-hotkey`.
  - Focused shortcuts: `Esc` and `q` when the terminal or `--debug` preview window has focus.
  - Safety invariant: Every pause or exit immediately releases any held mouse button.

---

## 2. Tech Stack Recommendation

Rust compiles to a compact native binary with deterministic memory usage, no garbage-collection pauses, and low background CPU overhead.

| Subsystem | Recommended Choice | Alternatives Considered | Tradeoffs |
| :--- | :--- | :--- | :--- |
| **Language** | **Rust** (stable) | Python, C++ | Matches C++ speed and low RAM without GC pauses. Slower initial CV prototyping than Python, but much lighter at runtime. |
| **Camera Capture** | **`nokhwa`** behind a `CameraSource` trait | Direct `v4l` + Windows `windows` crate; `opencv` | One cross-platform API (V4L2 on Linux, Media Foundation on Windows) without pulling in OpenCV. Trait isolation makes backend replacement simple if a webcam quirks out. |
| **Hand Landmark Inference** | **`ort` v2** (ONNX Runtime) running MediaPipe `palm_detection_lite.onnx` + `hand_landmark_lite.onnx` | MediaPipe C++ FFI, `tract`, `tflitec` | Fast CPU SIMD execution (AVX2/NEON) and prebuilt binaries without Bazel builds. Requires ~250 lines of Rust for SSD anchor decoding, NMS, and rotated ROI cropping. |
| **OS Mouse Control** | **`enigo`** (`SendInput` on Windows, `x11rb` on Linux X11) behind a `PointerBackend` trait | `rdev`, direct XTest/Win32 calls | Unified cross-platform API for Windows and Linux X11. Keeping it behind a trait lets us optimize or swap platform calls later without touching the FSM. |
| **Monitor Geometry** | **`display-info`** | Platform-specific Win32/XRandR queries | Clean cross-platform enumeration of monitor bounds, scale factors, and primary display. |
| **Safety Shortcuts** | **`global-hotkey`** + focused `Esc`/`q` | `rdev::listen`, polling loops | OS-registered global chords use near-zero CPU. Focused `Esc`/`q` covers terminal and `--debug` window control without intercepting normal typing. |
| **Debug Overlay** | **`minifb`** (enabled only with `--debug`) | `egui`/`eframe`, OpenCV `highgui` | Tiny raw-framebuffer window with zero GPU/UI overhead when running headless. |
| **Config & Telemetry** | **`serde` + `toml`**, **`clap`**, **`tracing`** | JSON, `println!` | Human-readable config file, clean CLI overrides, and structured latency/event logs. |

---

## 3. System Architecture

`Cursand` uses a **bounded, latest-frame pipeline**. Camera frames never queue up behind inference, so end-to-end latency stays bounded even under brief CPU spikes.

```text
+--------------------+     size-1 mailbox     +-------------------------------------+
|  Capture Thread    |    (drop oldest)       |     Tracking & Control Thread       |
|                    | ---------------------> |                                     |
|  Webcam 640x480    |                        |  1. Mirror + ROI Acquire / Track    |
|  YUYV/MJPEG -> RGB |                        |  2. ONNX Inference (ort)            |
+--------------------+                        |  3. Aspect-Corrected Features       |
                                              |  4. Gesture FSM (Hysteresis/Debounce|
+--------------------+     atomic flags       |  5. Active Box Map + One Euro Filter|
|  Hotkey / UI Thread| ---------------------> |  6. PointerBackend (enigo)          |
|  - Ctrl+Alt+P / Q  |  (paused, quit,        +-------------------------------------+
|  - Esc / q focused |   debug_enabled)                         |
|  - minifb overlay  | <----------------------------------------+
+--------------------+        throttled debug snapshot (Arc/slot)
```

### Pipeline Stages

1. **Video Capture (`Capture Thread`):** Reads frames at `640x480` (or `640x360`) at 30–60 FPS, converts to RGB24, tags each frame with a monotonic `Instant`, and writes into a size-1 latest-frame slot. Any unread older frame is overwritten.
2. **Hand Landmark Detection (`Tracking & Control Thread`):**
   - **Acquire mode (no active hand):** Resizes the frame to `192x192`, runs `palm_detection_lite.onnx`, decodes SSD anchors, applies Non-Maximum Suppression (NMS), and computes a rotated hand ROI.
   - **Track mode (hand locked):** Skips palm detection. Computes the next rotated ROI from the previous frame's 21 landmarks, crops and warps to `224x224`, runs `hand_landmark_lite.onnx`, and projects landmarks back into full-frame coordinates.
   - Returns to Acquire mode if presence confidence stays below `0.50` for 3 consecutive frames (`~90 ms`).
3. **Feature Extraction:** Converts normalized landmarks into aspect-corrected space and computes rigid palm scale, palm centroid, finger extension ratios, and pinch distances.
4. **Gesture State Machine (FSM):** Applies hysteresis, entry confirmation timers, cooldowns, and click-lock breakaway to emit discrete pointer commands (`Move`, `LeftDown`, `LeftUp`, `RightClick`, `Pause`, `Resume`).
5. **Coordinate Mapping & Smoothing:** Mirrors the X coordinate (`1.0 - x`), maps the inner active camera box to `[0.0, 1.0]` screen space, filters with a One Euro Filter, applies a micro-deadzone, and converts to target monitor pixels.
6. **OS Input Injection (`PointerBackend`):** Issues absolute cursor moves and button transitions via `enigo`.
   - **Safety Invariant:** Any transition into `PausedByFist`, `PausedByHotkey`, `NoHand`, or shutdown immediately emits `LeftUp` if the left button is currently held.

---

## 4. Gesture and Smoothing Design

### Coordinate Space & Drift Prevention

MediaPipe outputs 21 normalized landmarks (`0` = wrist, `4` = thumb tip, `5/9/17` = index/middle/pinky MCP knuckles, `8/12/16/20` = index/middle/ring/pinky tips, `6/10/14/18` = PIP joints).

- **Aspect-corrected coordinates:** Before measuring any Euclidean distance, scale `x` by frame aspect ratio:
  $$(x', y') = (x \cdot \text{aspect\_ratio},\; y)$$
  This keeps horizontal and vertical distances on the same scale on 16:9 and 4:3 webcams.
- **Scale-invariant hand size ($S$):** Measure hand size from rigid palm bones rather than fingertips:
  $$S = \max(\|L_9 - L_0\|_2,\; \|L_5 - L_{17}\|_2)$$
  Because palm bones do not flex when fingers curl or pinch, $S$ stays stable across distances and gestures.
- **Cursor anchor ($P_{\text{cursor}}$):** Track the rigid palm centroid instead of the index fingertip (`L_8`), so curling or pinching does not pull the cursor off target:
  $$P_{\text{cursor}} = \frac{L_0 + L_5 + L_9 + L_{17}}{4}$$
- **Click-lock breakaway zone (Pinch Drift Prevention):** When index pinch confirms and emits `LeftDown`, enter `LeftPinchHold` and lock the cursor at the click point. Suppress movement until either:
  - Palm centroid moves `> 12 px` in screen space from the lock point (immediate drag intent), or
  - Held duration exceeds `180 ms` **and** palm centroid moves `> 6 px`.
  Releasing before breakaway performs a clean, drift-free single click. Crossing breakaway transitions to `DragActive` and resumes smoothed palm-centroid tracking until pinch release.

### Gesture Detection Formulas

| Gesture | Scale-Invariant Condition | Hysteresis (Enter / Exit) | Debounce & Cooldown |
| :--- | :--- | :--- | :--- |
| **Finger Extended** (each non-thumb finger $f$) | Wrist-distance ratio $r_f = \frac{\|T_f - L_0\|_2}{\|P_f - L_0\|_2}$ (tip $T_f$, PIP $P_f$) | Extended: $r_f > 1.12$<br>Curled: $r_f < 0.94$ | Per-frame feature |
| **Open Palm (`Move`)** | $\ge 3$ non-thumb fingers extended, no active pinch, not in fist | Enter: open condition holds<br>Exit: transitions to pinch, fist, or lost | `30 ms` entry delay after fist release |
| **Index Pinch (`LeftPinchHold` / `DragActive`)** | $d_{\text{idx}} = \|L_8 - L_4\|_2 / S$, plus $d_{\text{idx}} < d_{\text{mid}} - 0.07$, and ring + pinky not curled together | Enter: $d_{\text{idx}} < 0.28$<br>Release: $d_{\text{idx}} > 0.38$ | `35 ms` confirm;<br>`160 ms` post-release cooldown |
| **Middle Pinch (`RightPinch`)** | $d_{\text{mid}} = \|L_{12} - L_4\|_2 / S$, plus $d_{\text{mid}} < d_{\text{idx}} - 0.07$, and not a full fist | Enter: $d_{\text{mid}} < 0.28$<br>Release: $d_{\text{mid}} > 0.38$ | `45 ms` confirm;<br>`220 ms` post-release cooldown |
| **Closed Fist (`PausedByFist`)** | All 4 non-thumb fingers curled ($r_f < 0.94$) and mean fingertip-to-$P_{\text{cursor}}$ distance $< 0.85 \cdot S$ | Enter: all 4 curled<br>Exit: $\ge 2$ fingers reach $r_f > 1.08$ | `80 ms` enter confirm;<br>`60 ms` exit confirm |

**False-click prevention during fist closure:** Closing a hand briefly brings index and middle tips closer to the thumb. The `35–45 ms` pinch confirmation window, the `d_idx < d_mid - 0.07` margin, and checking that ring/pinky are not simultaneously curling prevent accidental clicks when closing into a fist.

### State Machine

```text
                       (Ctrl+Alt+P / Esc / q)
  +-------------------------------------------------------------------+
  v                                                                   |
[PausedByHotkey] <---(Ctrl+Alt+P)---> [NoHand] <---(hand lost)---+    |
                                         |                       |    |
                                    (palm open)                  |    |
                                         v                       |    |
  [PausedByFist] <---(fist 80ms)---> [ Move ] -------------------+----+
        ^             (open 60ms)     |    |                     |
        |                             |    +--(mid pinch 45ms)-> [RightPinch]
        |                             |                          (emit RightClick;
        |                             |                           wait release)
        |                             v
        |                     [LeftPinchHold]
        |                      - emit LeftDown
        |                      - freeze cursor in breakaway zone
        |                       /            \
        |           (pinch release)      (breakaway >12px or >6px@180ms)
        |                 /                    \
        |                v                      v
        |         (emit LeftUp -> Move)   [DragActive]
        |                                  - move cursor while pinched
        +-----(fist / hand lost: LeftUp)--- (pinch release -> LeftUp -> Move)
```

### Coordinate Mapping and One Euro Filter

1. **Active Inner Box:** Mirror X (`1.0 - x`), then map a comfortable inner region (default `x in [0.18, 0.82]`, `y in [0.15, 0.78]`) to `[0.0, 1.0]` screen coordinates and clamp outside values. Automatically adjust box height or width to match the target monitor's aspect ratio so X and Y sensitivity feel uniform.
2. **One Euro Filter (Casiez et al.):** Apply independent filters to normalized `x` and `y` using actual elapsed frame time `dt`:
   - Velocity smoothing cutoff: `d_cutoff = 1.0 Hz`.
   - Adaptive position cutoff: $f_c = f_{c,\min} + \beta \cdot |\hat{\dot{x}}|$.
   - Default tuning in normalized `[0, 1]` space: `min_cutoff = 1.2 Hz` (stabilizes stationary hover) and `beta = 2.5` (eliminates lag during fast sweeps).
   - Post-filter micro-deadzone: suppress cursor updates smaller than `~1.5 px` so tiny sub-pixel noise does not jiggle the pointer over small targets.
3. **Filter Reset:** Reset filter history whenever resuming from `NoHand`, `PausedByFist`, or `PausedByHotkey` so the cursor jumps cleanly to the new position rather than drifting across the screen from an old coordinate.

---

## 5. Edge Cases

- **Poor lighting / motion blur:** Low light drops model confidence. Apply a 2–3 frame grace window (`< 0.50` confidence for up to `~90 ms`) before declaring `NoHand`, preventing brief 1-frame flicker from canceling a drag. Compute mean frame luma periodically and display a low-light warning in `--debug` / logs when average luma falls below threshold.
- **Hand leaving the frame:** If $P_{\text{cursor}}$ crosses a soft outer boundary (`[0.03, 0.97]`) or confidence drops out for `> 90 ms`, transition to `NoHand`, pause cursor movement, and emit `LeftUp` immediately if a drag or pinch was active.
- **Multi-hand frames:**
  - In **Track mode**, ROI cropping stays locked around the active hand, so a second hand entering the background does not steal focus.
  - In **Acquire mode**, score candidate palms deterministically: match preferred handedness (`Any` / `Right` / `Left`), favor larger scale $S$ (foreground user), and favor proximity to the last known hand position.
- **Multi-monitor setups:**
  - Default to mapping the active inner box to the **primary monitor** (or a configured monitor index via `display-info`) so precision remains high and aspect ratio does not distort across wide multi-screen spans.
  - Support an optional `monitor = "all"` virtual-desktop mode for users who prefer continuous cross-monitor movement.
- **Click vs. click-and-hold vs. drag-and-drop:**
  - Short index pinch (`< 180 ms` and `< 12 px` movement) behaves as a clean single click; two quick pinches trigger OS double-click naturally thanks to the `160 ms` post-release cooldown.
  - Holding an index pinch without moving past `6 px` holds `LeftDown` in place (useful for holding scrollbar arrows).
  - Moving past breakaway enters `DragActive` and carries the dragged item smoothly until pinch release.
- **Windows and Linux X11 specifics:**
  - On Windows, map virtual-desktop coordinates cleanly when DPI scaling (`> 100%`) differs across monitors.
  - On Linux X11, ensure `enigo` connects cleanly to `$DISPLAY` and releases grabbed state safely on `SIGINT`/`SIGTERM` or `Ctrl+Alt+Q`.

---

## 6. Performance Strategy

### Resource & Latency Targets
- **Frame rate:** `>= 30 FPS` steady-state on CPU (45–60 FPS on 60 Hz webcams).
- **End-to-end latency:** `< 35 ms` p95 from frame capture timestamp to OS input injection.
- **CPU & RAM:** `< 15–25%` of one modern laptop CPU core (`< 10%` total multi-core), `< 80 MB` RSS memory in headless mode.

### Optimization Techniques
1. **Capture Resolution:** Request `640x480` or `640x360` from the webcam. Higher resolutions add USB transfer and RGB conversion cost with zero landmark benefit because the models take `192x192` and `224x224` inputs.
2. **Lite Models & ONNX Threading:** Run MediaPipe **Lite** ONNX models with `GraphOptimizationLevel::Level3` and `intra_threads = 2` (configurable `1..=4`) so inference stays fast without saturating all CPU cores.
3. **Two-Stage ROI Skip:** Run `palm_detection_lite` only during Acquire mode (`< 2%` of frames in normal use). Running only `hand_landmark_lite` on tracked frames cuts inference work nearly in half.
4. **Zero-Allocation Hot Loop:** Pre-allocate the RGB frame buffer, `192x192x3` palm tensor, and `224x224x3` landmark tensor once at startup and reuse them on every frame.

### Measurement & Benchmarking
- **`--stats` live telemetry:** Record monotonic timestamps across 5 boundaries (`capture`, `preprocess`, `infer`, `gesture_filter`, `inject`) in a 120-frame ring buffer. Print every 2 seconds: effective FPS, dropped frames, p50/p95 stage and total latency (ms), and palm-detector invocation percentage.
- **Offline JSONL replay:** Record synthetic and captured 21-landmark streams to JSONL so gesture FSM and smoothing changes can be regression-tested and benchmarked deterministically via `cargo test`.
- **OS resource verification:** Measure 60-second active tracking CPU% and RSS memory with `pidstat -u -r -p <pid> 1` on Linux X11 and Task Manager / Performance Monitor on Windows.

---

## 7. Project Structure

```text
Cursand/
├── Cargo.toml
├── config.default.toml
├── models/
│   ├── palm_detection_lite.onnx
│   └── hand_landmark_lite.onnx
├── scripts/
│   └── fetch_models.sh              # Optional helper + SHA-256 verification
├── src/
│   ├── main.rs                      # CLI wiring, thread lifecycle, graceful shutdown
│   ├── config.rs                    # TOML config loading, CLI overrides, validation
│   ├── camera/
│   │   ├── mod.rs                   # CameraSource trait + size-1 latest-frame mailbox
│   │   └── nokhwa_backend.rs        # Windows Media Foundation & Linux V4L2 capture
│   ├── vision/
│   │   ├── mod.rs                   # HandTracker (Acquire vs. Track state & grace window)
│   │   ├── palm_detector.rs         # ort SSD inference, anchor decode, NMS
│   │   ├── landmark_model.rs        # ort 21-point landmark inference
│   │   └── roi.rs                   # Rotated affine crop/warp and back-projection
│   ├── control/
│   │   ├── mod.rs
│   │   ├── features.rs              # Aspect correction, rigid scale S, palm centroid, ratios
│   │   ├── gesture_fsm.rs           # Hysteresis, debounce, click-lock breakaway, fist pause
│   │   ├── mapper.rs                # X-mirror, active inner box, display-info bounds
│   │   └── one_euro.rs              # Adaptive One Euro Filter + deadzone + reset
│   ├── input/
│   │   ├── mod.rs                   # PointerBackend trait + button-state safety guard
│   │   └── enigo_backend.rs         # Windows SendInput & Linux X11 (x11rb) backend
│   ├── hotkey.rs                    # Global Ctrl+Alt+P / Ctrl+Alt+Q + focused Esc / q
│   ├── overlay.rs                   # Optional --debug minifb visualization window
│   └── metrics.rs                   # 5-stage ring-buffer FPS and p50/p95 latency tracker
└── tests/
    ├── gesture_fsm_tests.rs         # Synthetic sequences: pinches, breakaway drag, fist pause
    └── smoothing_tests.rs           # One Euro Filter jitter attenuation & step response
```

---

## 8. Milestones & Risks

### Milestones
The detailed task breakdown, acceptance criteria, and verification steps live in [todo.md](file:///home/ako/Personal/DevEnv/Projects/BigProject/Cursand/tasks/todo.md):
- **Phase 1 (Tasks 1–4): MVP Tracking, Movement, and Clicks** — Scaffold, webcam capture, two-stage ONNX hand tracker, X11/Windows cursor movement, index/middle clicks, and safety shortcuts.
- **Phase 2 (Tasks 5–7): Accuracy, Smoothing, Drag-and-Drop, and Edge Cases** — Scale-invariant features, closed-fist pause, index-pinch click-lock/drag breakaway, active inner box + One Euro Filter, multi-monitor bounds, and edge-case hardening.
- **Phase 3 (Tasks 8–10): Debug Overlay, Performance Tuning, and Packaging** — Optional `minifb` overlay, zero-allocation hot loop + `--stats` + JSONL replay tests, and model setup + Windows/Linux X11 docs.

### Risks and Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| ONNX MediaPipe model tensor layout / normalization mismatch across exports | High | Pin exact model URLs and SHA-256 checksums in the fetch script; validate output shapes and landmark positions on a known reference image in Phase 1. |
| False clicks when transitioning between open palm and closed fist | High | Require `35–45 ms` pinch confirmation, `d_idx < d_mid - 0.07` separation, and non-curled ring/pinky guard; test transitions in `gesture_fsm_tests.rs`. |
| Stuck mouse button when hand leaves frame or app exits mid-drag | High | Enforce a central `PointerGuard` / safety invariant that emits `LeftUp` on any transition to `NoHand`, `PausedByFist`, `PausedByHotkey`, or shutdown. |
| High DPI scaling mismatch on multi-monitor Windows setups | Medium | Query logical/physical monitor bounds via `display-info` and verify `enigo` coordinate space on scaled Windows displays during Phase 2. |
| `global-hotkey` chord conflicts with other apps | Low | Make pause (`Ctrl+Alt+P`) and quit (`Ctrl+Alt+Q`) configurable in `config.default.toml`, with focused `Esc`/`q` always active as backup. |
