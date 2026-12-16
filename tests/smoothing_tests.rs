use std::time::{Duration, Instant};

use cursand::config::AppConfig;
use cursand::control::gesture_fsm::GestureState;
use cursand::control::mapper::{resolve_target_rect, CoordinateMapper, MonitorRect};
use cursand::control::one_euro::{CursorDeadzone, OneEuroFilter1D, OneEuroFilter2D};
use cursand::control::CursorController;
use cursand::input::PointerAction;
use cursand::vision::HandObservation;

fn open_palm_obs(center_x: f32, center_y: f32) -> HandObservation {
    let offsets = [
        [0.00, 0.06],
        [-0.04, 0.04],
        [-0.06, 0.01],
        [-0.08, -0.02],
        [-0.09, -0.05],
        [-0.03, -0.02],
        [-0.03, -0.06],
        [-0.03, -0.09],
        [-0.03, -0.12],
        [0.00, -0.03],
        [0.00, -0.07],
        [0.00, -0.10],
        [0.00, -0.14],
        [0.03, -0.02],
        [0.03, -0.06],
        [0.03, -0.09],
        [0.03, -0.12],
        [0.05, -0.01],
        [0.05, -0.04],
        [0.05, -0.07],
        [0.05, -0.09],
    ];
    let mut lm = [[0.0f32; 3]; 21];
    for i in 0..21 {
        lm[i][0] = center_x + offsets[i][0];
        lm[i][1] = center_y + offsets[i][1];
    }
    HandObservation {
        landmarks_norm: lm,
        landmarks_px: lm,
        confidence: 0.95,
        handedness: 0.9,
        used_palm_detector: false,
        is_grace_frame: false,
    }
}

#[test]
fn one_euro_filter_attenuates_stationary_jitter_over_60_percent() {
    let mut filter = OneEuroFilter2D::new(1.2, 2.5, 1.0);
    let t0 = Instant::now();

    let mut raw_sq = 0.0f32;
    let mut filt_sq = 0.0f32;
    let n = 120usize;

    for i in 0..n {
        let sign_x = if i % 2 == 0 { 1.0 } else { -1.0 };
        let sign_y = if (i / 2) % 2 == 0 { 1.0 } else { -1.0 };
        let nx = 0.5 + 0.008 * sign_x;
        let ny = 0.5 + 0.008 * sign_y;
        let out = filter.filter([nx, ny], t0 + Duration::from_millis((i as u64) * 33));

        if i >= 15 {
            raw_sq += (nx - 0.5).powi(2) + (ny - 0.5).powi(2);
            filt_sq += (out[0] - 0.5).powi(2) + (out[1] - 0.5).powi(2);
        }
    }

    let raw_rms = (raw_sq / (n - 15) as f32).sqrt();
    let filt_rms = (filt_sq / (n - 15) as f32).sqrt();
    assert!(
        filt_rms < raw_rms * 0.4,
        "expected >60% jitter reduction: raw_rms={raw_rms}, filt_rms={filt_rms}"
    );
}

#[test]
fn one_euro_filter_tracks_fast_step_without_sluggish_lag() {
    let mut one_euro = OneEuroFilter1D::new(1.2, 2.5, 1.0);
    let mut fixed_low_pass = OneEuroFilter1D::new(1.2, 0.0, 1.0);
    let dt = 1.0 / 30.0;

    // Warm up at 0.1
    for _ in 0..10 {
        one_euro.filter(0.1, dt);
        fixed_low_pass.filter(0.1, dt);
    }

    // Step to 0.9 and check response after 3 frames (100 ms)
    let mut oe_out = 0.0;
    let mut lp_out = 0.0;
    for _ in 0..3 {
        oe_out = one_euro.filter(0.9, dt);
        lp_out = fixed_low_pass.filter(0.9, dt);
    }

    assert!(oe_out > 0.80, "One Euro should reach >0.80 in 3 frames, got {oe_out}");
    assert!(
        oe_out > lp_out + 0.20,
        "One Euro ({oe_out}) should respond much faster than fixed 1.2 Hz LPF ({lp_out})"
    );
}

#[test]
fn filter_reset_prevents_drift_when_resuming_after_pause() {
    let mut cfg = AppConfig::default();
    cfg.camera.mirror_x = false;
    let target = MonitorRect::from_size(1920, 1080);
    let mut ctrl = CursorController::new(&cfg, target);

    let t0 = Instant::now();
    let left_hand = open_palm_obs(0.22, 0.50);
    let out = ctrl.update(t0, Some(&left_hand), 640, 480, false);
    assert_eq!(out.state, GestureState::Move);

    // Pause via hotkey, then move hand to the opposite side and resume
    ctrl.update(t0 + Duration::from_millis(33), Some(&left_hand), 640, 480, true);
    let right_hand = open_palm_obs(0.78, 0.50);
    let out = ctrl.update(t0 + Duration::from_millis(66), Some(&right_hand), 640, 480, false);
    assert_eq!(out.state, GestureState::Move);

    let move_x = out
        .actions
        .iter()
        .find_map(|a| match a {
            PointerAction::MoveAbs { x, .. } => Some(*x),
            _ => None,
        })
        .expect("resuming must emit MoveAbs");
    assert!(
        move_x > 1650,
        "resumed cursor should snap near right edge without lagging from old position, got x={move_x}"
    );
}

#[test]
fn deadzone_suppresses_sub_radius_motion() {
    let mut dz = CursorDeadzone::new(1.5);
    assert_eq!(dz.apply([100.0, 100.0]), [100.0, 100.0]);
    assert_eq!(dz.apply([100.8, 100.9]), [100.0, 100.0]);
    assert_eq!(dz.apply([103.0, 100.0]), [103.0, 100.0]);
}

#[test]
fn coordinate_mapper_reaches_all_four_corners_and_resolves_monitors() {
    let monitors = vec![
        MonitorRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            is_primary: true,
        },
        MonitorRect {
            x: 1920,
            y: 0,
            width: 2560,
            height: 1440,
            is_primary: false,
        },
    ];

    let primary = resolve_target_rect(&monitors, "primary").unwrap();
    assert_eq!(primary.width, 1920);
    let second = resolve_target_rect(&monitors, "1").unwrap();
    assert_eq!(second.x, 1920);
    let all = resolve_target_rect(&monitors, "all").unwrap();
    assert_eq!(all.width, 4480);
    assert_eq!(all.height, 1440);

    let mapper = CoordinateMapper::new([0.18, 0.15, 0.82, 0.78], true, 640, 480, primary);
    let [bx1, by1, bx2, by2] = mapper.effective_box();

    // Aspect ratio of effective box in physical camera coords must match 16:9 monitor.
    let box_phys_aspect = ((bx2 - bx1) * (640.0 / 480.0)) / (by2 - by1);
    assert!((box_phys_aspect - (1920.0 / 1080.0)).abs() < 1e-3);

    // Mirrored corners map cleanly to (0, 0) and (1919, 1079)
    let top_left = mapper.norm_to_screen_px(mapper.map_to_norm([1.0 - bx1, by1]));
    let bottom_right = mapper.norm_to_screen_px(mapper.map_to_norm([1.0 - bx2, by2]));
    assert!((top_left[0] - 0.0).abs() < 1e-3);
    assert!((top_left[1] - 0.0).abs() < 1e-3);
    assert!((bottom_right[0] - 1919.0).abs() < 1e-3);
    assert!((bottom_right[1] - 1079.0).abs() < 1e-3);
}
