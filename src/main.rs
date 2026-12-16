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
use cursand::vision::{estimate_mean_luma, HandTracker, PreferredHand};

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

    tracing::info!(
        monitor_x = target_monitor.x,
        monitor_y = target_monitor.y,
        monitor_w = target_monitor.width,
        monitor_h = target_monitor.height,
        effective_box = ?controller.effective_box(),
        preferred_hand = %cfg.control.preferred_hand,
        dry_run = cli.dry_run,
        pause_hotkey = %cfg.hotkeys.pause,
        quit_hotkey = %cfg.hotkeys.quit,
        "Cursand started (Esc/q in focused terminal or global quit chord to exit)"
    );

    let mut processed_frames: u64 = 0;
    let mut last_low_light_warn: Option<Instant> = None;

    // Rolling --stats counters
    let mut stats_window_start = Instant::now();
    let mut stats_frames: u64 = 0;
    let mut stats_palm_runs: u64 = 0;
    let mut stats_hands_seen: u64 = 0;
    let mut stats_grace_frames: u64 = 0;
    let mut stats_latency_sum_ms: f64 = 0.0;
    let mut prev_dropped: u64 = 0;

    while !flags.should_exit() {
        if let Some(limit) = cli.max_frames {
            if processed_frames >= limit {
                break;
            }
        }

        let Some(frame) = mailbox.take_timeout(Duration::from_millis(100)) else {
            continue;
        };
        processed_frames += 1;

        if processed_frames % 30 == 1 {
            let mean_luma = estimate_mean_luma(&frame.rgb);
            if mean_luma < cfg.control.low_light_luma_threshold
                && last_low_light_warn
                    .is_none_or(|prev| prev.elapsed() >= Duration::from_secs(10))
            {
                tracing::warn!(
                    mean_luma = format_args!("{mean_luma:.1}"),
                    threshold = cfg.control.low_light_luma_threshold,
                    "low lighting detected; hand tracking accuracy may degrade"
                );
                last_low_light_warn = Some(Instant::now());
            }
        }

        let now = Instant::now();
        let hotkey_paused = flags.is_paused();

        let obs = if hotkey_paused {
            tracker.reset();
            None
        } else {
            let res = tracker.track(&frame.rgb, frame.width, frame.height)?;
            if res.is_none() || res.as_ref().is_some_and(|o| o.used_palm_detector) {
                stats_palm_runs += 1;
            }
            if let Some(ref o) = res {
                stats_hands_seen += 1;
                if o.is_grace_frame {
                    stats_grace_frames += 1;
                }
            }
            res
        };

        let ctrl_out = controller.update(
            now,
            obs.as_ref(),
            frame.width,
            frame.height,
            hotkey_paused,
        );
        for action in ctrl_out.actions {
            backend.apply(action)?;
        }

        let latency_ms = frame.captured_at.elapsed().as_secs_f64() * 1000.0;
        stats_frames += 1;
        stats_latency_sum_ms += latency_ms;

        if cli.stats && stats_window_start.elapsed() >= Duration::from_secs(2) {
            let elapsed = stats_window_start.elapsed().as_secs_f64();
            let fps = stats_frames as f64 / elapsed;
            let avg_ms = stats_latency_sum_ms / (stats_frames.max(1) as f64);
            let total_dropped = mailbox.dropped_frames();
            let window_dropped = total_dropped.saturating_sub(prev_dropped);
            prev_dropped = total_dropped;

            tracing::info!(
                fps = format_args!("{fps:.1}"),
                avg_latency_ms = format_args!("{avg_ms:.2}"),
                dropped = window_dropped,
                hands_seen = stats_hands_seen,
                grace = stats_grace_frames,
                palm_runs = stats_palm_runs,
                state = ?ctrl_out.state,
                "pipeline stats"
            );

            stats_window_start = Instant::now();
            stats_frames = 0;
            stats_palm_runs = 0;
            stats_hands_seen = 0;
            stats_grace_frames = 0;
            stats_latency_sum_ms = 0.0;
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
        "missing ONNX model at '{}'. Download it from:\n  {}",
        path.display(),
        url
    );
}
