use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use clap::Parser;
use tracing_subscriber::EnvFilter;

use cursand::camera::{open_camera, spawn_capture_thread, FrameMailbox};
use cursand::config::{AppConfig, CliArgs};
use cursand::control::mapper::{enumerate_monitors, resolve_target_rect, MonitorRect};
use cursand::control::CursorController;
use cursand::hotkey::{ControlFlags, HotkeyGuard};
use cursand::input::enigo_backend::EnigoBackend;
use cursand::input::{DryRunBackend, PointerBackend};
use cursand::metrics::{PipelineMetrics, StageSample};
use cursand::overlay::{DebugOverlay, OverlayFrameData};
use cursand::vision::{estimate_mean_luma, HandTracker, PreferredHand, TrackOutcome};

const PALM_MODEL_URL: &str =
    "https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx";
const LANDMARK_MODEL_URL: &str =
    "https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx";

fn main() -> Result<()> {
    let cli = CliArgs::parse();
    init_logging();

    let mut cfg = AppConfig::load(cli.config.as_deref())?;
    cfg.apply_cli(&cli)?;

    ensure_model_exists(&cfg.models.palm_model_path, PALM_MODEL_URL)?;
    ensure_model_exists(&cfg.models.landmark_model_path, LANDMARK_MODEL_URL)?;

    let flags = Arc::new(ControlFlags::new());
    let _hotkey_guard = HotkeyGuard::start(&cfg.hotkeys, Arc::clone(&flags))?;

    let camera = open_camera(&cfg.camera)?;
    let (cam_w, cam_h) = camera.resolution();
    cfg.camera.width = cam_w;
    cfg.camera.height = cam_h;

    let mailbox = Arc::new(FrameMailbox::new());
    let stop_capture = Arc::new(AtomicBool::new(false));
    let capture_handle =
        spawn_capture_thread(camera, Arc::clone(&mailbox), Arc::clone(&stop_capture));

    let preferred_hand = PreferredHand::parse(&cfg.control.preferred_hand);
    let mut tracker = HandTracker::load(&cfg.models, preferred_hand)?;
    let mut backend: Box<dyn PointerBackend> = if cli.dry_run {
        Box::new(DryRunBackend::new())
    } else {
        Box::new(EnigoBackend::new()?)
    };

    let target_monitor = resolve_monitor(&cfg, &*backend, cli.dry_run)?;
    let mut controller = CursorController::new(&cfg, target_monitor);
    let mut overlay = if cli.debug {
        Some(DebugOverlay::new(cam_w as usize, cam_h as usize)?)
    } else {
        None
    };

    tracing::info!(
        monitor_x = target_monitor.x,
        monitor_y = target_monitor.y,
        monitor_w = target_monitor.width,
        monitor_h = target_monitor.height,
        effective_box = ?controller.effective_box(),
        preferred_hand = %cfg.control.preferred_hand,
        debug_overlay = cli.debug,
        dry_run = cli.dry_run,
        pause_hotkey = %cfg.hotkeys.pause,
        quit_hotkey = %cfg.hotkeys.quit,
        "Cursand started (Esc/q in focused terminal/overlay or global quit chord to exit)"
    );

    let mut processed_frames: u64 = 0;
    let mut last_low_light_warn: Option<Instant> = None;
    let mut last_mean_luma = 128.0f32;
    let mut last_fps = 0.0f64;
    let mut last_p95_ms = 0.0f64;
    let mut metrics = PipelineMetrics::new(120);

    while !flags.should_exit() {
        if let Some(limit) = cli.max_frames {
            if processed_frames >= limit {
                break;
            }
        }

        let Some(frame) = mailbox.take_timeout(Duration::from_millis(100)) else {
            continue;
        };
        let t_dequeued = Instant::now();
        let capture_ms = t_dequeued
            .saturating_duration_since(frame.captured_at)
            .as_secs_f64()
            * 1000.0;
        processed_frames += 1;

        if processed_frames % 30 == 1 {
            last_mean_luma = estimate_mean_luma(&frame.rgb);
            if last_mean_luma < cfg.control.low_light_luma_threshold
                && last_low_light_warn
                    .is_none_or(|prev| prev.elapsed() >= Duration::from_secs(10))
            {
                tracing::warn!(
                    mean_luma = format_args!("{last_mean_luma:.1}"),
                    threshold = cfg.control.low_light_luma_threshold,
                    "low lighting detected; hand tracking accuracy may degrade"
                );
                last_low_light_warn = Some(Instant::now());
            }
        }

        let hotkey_paused = flags.is_paused();
        let t_infer = Instant::now();
        let outcome = if hotkey_paused {
            tracker.reset();
            TrackOutcome {
                observation: None,
                used_palm_detector: false,
            }
        } else {
            tracker.track_with_meta(&frame.rgb, frame.width, frame.height)?
        };
        let infer_ms = t_infer.elapsed().as_secs_f64() * 1000.0;

        let t_ctrl = Instant::now();
        let ctrl_out = controller.update(
            t_ctrl,
            outcome.observation.as_ref(),
            frame.width,
            frame.height,
            hotkey_paused,
        );
        let control_ms = t_ctrl.elapsed().as_secs_f64() * 1000.0;

        let t_inj = Instant::now();
        for action in &ctrl_out.actions {
            backend.apply(*action)?;
        }
        let inject_ms = t_inj.elapsed().as_secs_f64() * 1000.0;

        let t_ov = Instant::now();
        let mut keep_running = true;
        if let Some(ref mut ov) = overlay {
            let ov_data = OverlayFrameData {
                rgb: &frame.rgb,
                frame_w: frame.width,
                frame_h: frame.height,
                mirror_x: cfg.camera.mirror_x,
                effective_box: controller.effective_box(),
                soft_margin: cfg.control.soft_frame_margin,
                obs: outcome.observation.as_ref(),
                features: ctrl_out.features.as_ref(),
                state: ctrl_out.state,
                fps: last_fps,
                p95_latency_ms: last_p95_ms,
                low_light: last_mean_luma < cfg.control.low_light_luma_threshold,
                mean_luma: last_mean_luma,
            };
            keep_running = ov.render_and_poll(&ov_data, &flags);
        }
        let overlay_ms = t_ov.elapsed().as_secs_f64() * 1000.0;

        let total_e2e_ms = frame.captured_at.elapsed().as_secs_f64() * 1000.0;
        metrics.push(StageSample {
            capture_ms,
            infer_ms,
            control_ms,
            inject_ms,
            overlay_ms,
            total_e2e_ms,
            used_palm_detector: outcome.used_palm_detector,
            hand_detected: outcome.observation.is_some(),
            is_grace_frame: outcome
                .observation
                .as_ref()
                .is_some_and(|o| o.is_grace_frame),
        });

        mailbox.recycle(frame.rgb);

        if metrics.window_elapsed() >= Duration::from_secs(2) {
            let summary = metrics.snapshot(mailbox.dropped_frames(), true);
            last_fps = summary.fps;
            last_p95_ms = summary.total_e2e.p95;

            if cli.stats {
                tracing::info!(
                    fps = format_args!("{:.1}", summary.fps),
                    dropped = summary.dropped,
                    palm_pct = format_args!("{:.1}%", summary.palm_pct),
                    hands_seen = summary.hands_seen,
                    grace = summary.grace_frames,
                    e2e_p50_ms = format_args!("{:.2}", summary.total_e2e.p50),
                    e2e_p95_ms = format_args!("{:.2}", summary.total_e2e.p95),
                    cap_p95_ms = format_args!("{:.2}", summary.capture.p95),
                    inf_p95_ms = format_args!("{:.2}", summary.infer.p95),
                    ctrl_p95_ms = format_args!("{:.3}", summary.control.p95),
                    inj_p95_ms = format_args!("{:.3}", summary.inject.p95),
                    ov_p95_ms = format_args!("{:.2}", summary.overlay.p95),
                    state = ?ctrl_out.state,
                    "pipeline stats"
                );
            }
        }

        if !keep_running {
            break;
        }
    }

    backend.release_all()?;
    stop_capture.store(true, Ordering::SeqCst);
    mailbox.close();
    let _ = capture_handle.join();
    tracing::info!(processed_frames, "Cursand stopped cleanly");
    Ok(())
}

fn resolve_monitor(
    cfg: &AppConfig,
    backend: &dyn PointerBackend,
    dry_run: bool,
) -> Result<MonitorRect> {
    if dry_run {
        let (w, h) = backend.screen_size()?;
        return Ok(MonitorRect::from_size(w, h));
    }
    match enumerate_monitors().and_then(|mons| resolve_target_rect(&mons, &cfg.control.monitor)) {
        Ok(rect) => Ok(rect),
        Err(err) => {
            tracing::warn!(
                error = %err,
                monitor = %cfg.control.monitor,
                "failed to resolve configured monitor; falling back to primary screen size"
            );
            let (w, h) = backend.screen_size()?;
            Ok(MonitorRect::from_size(w, h))
        }
    }
}

fn init_logging() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,ort=warn"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

fn ensure_model_exists(path: &Path, url: &str) -> Result<()> {
    if path.exists() {
        return Ok(());
    }
    bail!(
        "missing ONNX model at '{}'. Run ./scripts/fetch_models.sh or download it from:\n  {}",
        path.display(),
        url
    );
}
