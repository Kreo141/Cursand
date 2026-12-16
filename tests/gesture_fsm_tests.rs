use std::time::{Duration, Instant};

use cursand::control::features::{extract_features, HandFeatures};
use cursand::control::gesture_fsm::{GestureFsm, GestureParams, GestureState};
use cursand::input::PointerAction;

fn make_open_palm_features() -> HandFeatures {
    HandFeatures {
        palm_centroid_norm: [0.5, 0.5],
        palm_scale: 0.2,
        index_pinch_ratio: 0.75,
        middle_pinch_ratio: 0.85,
        finger_ratios: [1.35, 1.40, 1.32, 1.25],
        mean_tip_to_palm_ratio: 1.5,
        extended_count: 4,
        open_resume_count: 4,
        curled_count: 0,
        ring_pinky_curled: false,
        is_fist_pose: false,
        is_open_palm_pose: true,
        is_in_soft_margin: true,
    }
}

fn make_fist_features() -> HandFeatures {
    HandFeatures {
        palm_centroid_norm: [0.5, 0.5],
        palm_scale: 0.2,
        index_pinch_ratio: 0.24,
        middle_pinch_ratio: 0.25,
        finger_ratios: [0.78, 0.76, 0.74, 0.72],
        mean_tip_to_palm_ratio: 0.65,
        extended_count: 0,
        open_resume_count: 0,
        curled_count: 4,
        ring_pinky_curled: true,
        is_fist_pose: true,
        is_open_palm_pose: false,
        is_in_soft_margin: true,
    }
}

fn build_synthetic_open_palm(center: [f32; 2], scale: f32, aspect: f32) -> [[f32; 3]; 21] {
    // Define hand in aspect-corrected coordinates around `center`, then divide X by `aspect`.
    let ac_pts: [[f32; 2]; 21] = [
        [0.00, 0.12],  // 0 wrist
        [-0.08, 0.08], // 1
        [-0.12, 0.02], // 2
        [-0.15, -0.04], // 3
        [-0.17, -0.09], // 4 thumb tip
        [-0.06, -0.04], // 5 index mcp
        [-0.06, -0.11], // 6 index pip
        [-0.06, -0.17], // 7
        [-0.06, -0.22], // 8 index tip
        [0.00, -0.05],  // 9 middle mcp
        [0.00, -0.12],  // 10 middle pip
        [0.00, -0.19],  // 11
        [0.00, -0.25],  // 12 middle tip
        [0.05, -0.04],  // 13 ring mcp
        [0.05, -0.11],  // 14 ring pip
        [0.05, -0.17],  // 15
        [0.05, -0.22],  // 16 ring tip
        [0.10, -0.02],  // 17 pinky mcp
        [0.10, -0.08],  // 18 pinky pip
        [0.10, -0.13],  // 19
        [0.10, -0.17],  // 20 pinky tip
    ];
    let mut lm = [[0.0f32; 3]; 21];
    for i in 0..21 {
        lm[i][0] = center[0] + (ac_pts[i][0] * scale) / aspect;
        lm[i][1] = center[1] + ac_pts[i][1] * scale;
    }
    lm
}

#[test]
fn features_are_scale_and_aspect_invariant() {
    let lm_near_4_3 = build_synthetic_open_palm([0.5, 0.5], 1.2, 4.0 / 3.0);
    let lm_far_16_9 = build_synthetic_open_palm([0.5, 0.5], 0.65, 16.0 / 9.0);

    let f_near = extract_features(&lm_near_4_3, 4.0 / 3.0);
    let f_far = extract_features(&lm_far_16_9, 16.0 / 9.0);

    assert!((f_near.index_pinch_ratio - f_far.index_pinch_ratio).abs() < 1e-4);
    assert!((f_near.middle_pinch_ratio - f_far.middle_pinch_ratio).abs() < 1e-4);
    assert!((f_near.mean_tip_to_palm_ratio - f_far.mean_tip_to_palm_ratio).abs() < 1e-4);
    for i in 0..4 {
        assert!((f_near.finger_ratios[i] - f_far.finger_ratios[i]).abs() < 1e-4);
    }
    assert!(f_near.is_open_palm_pose);
    assert!(!f_near.is_fist_pose);
}

#[test]
fn index_pinch_single_click_prevents_jitter_drift_and_respects_cooldown() {
    let mut fsm = GestureFsm::new(GestureParams::default());
    let t0 = Instant::now();
    let open = make_open_palm_features();

    // Enter Move
    let out = fsm.update(t0, Some(&open), Some([500.0, 500.0]), false);
    assert_eq!(out.state, GestureState::Move);
    assert_eq!(out.actions, vec![PointerAction::MoveAbs { x: 500, y: 500 }]);

    // Begin index pinch (needs 35 ms confirm)
    let mut pinch = make_open_palm_features();
    pinch.index_pinch_ratio = 0.20;
    pinch.middle_pinch_ratio = 0.70;

    let out = fsm.update(t0 + Duration::from_millis(20), Some(&pinch), Some([502.0, 501.0]), false);
    assert_eq!(out.state, GestureState::Move);
    assert!(out.actions.is_empty());

    let out = fsm.update(t0 + Duration::from_millis(60), Some(&pinch), Some([502.0, 501.0]), false);
    assert_eq!(out.state, GestureState::LeftPinchHold);
    assert_eq!(out.actions, vec![PointerAction::LeftDown]);

    // Micro-jitter <= 8 px while held must NOT emit MoveAbs or transition to DragActive
    let out = fsm.update(t0 + Duration::from_millis(120), Some(&pinch), Some([509.0, 503.0]), false);
    assert_eq!(out.state, GestureState::LeftPinchHold);
    assert!(out.actions.is_empty());

    // Release pinch -> LeftUp, clean zero-drift click
    let out = fsm.update(t0 + Duration::from_millis(140), Some(&open), Some([504.0, 502.0]), false);
    assert_eq!(out.state, GestureState::Move);
    assert_eq!(out.actions, vec![PointerAction::LeftUp]);

    // Immediate bounce during 160 ms cooldown is blocked
    let _ = fsm.update(t0 + Duration::from_millis(180), Some(&pinch), Some([504.0, 502.0]), false);
    let out = fsm.update(t0 + Duration::from_millis(230), Some(&pinch), Some([504.0, 502.0]), false);
    assert_eq!(out.state, GestureState::Move);
    assert!(!fsm.is_left_held());

    // Deliberate second click after 160 ms cooldown succeeds
    let _ = fsm.update(t0 + Duration::from_millis(310), Some(&pinch), Some([504.0, 502.0]), false);
    let out = fsm.update(t0 + Duration::from_millis(355), Some(&pinch), Some([504.0, 502.0]), false);
    assert_eq!(out.state, GestureState::LeftPinchHold);
    assert_eq!(out.actions, vec![PointerAction::LeftDown]);
}

#[test]
fn index_pinch_breakaway_transitions_to_drag_active() {
    let mut fsm = GestureFsm::new(GestureParams::default());
    let t0 = Instant::now();
    let open = make_open_palm_features();
    let mut pinch = make_open_palm_features();
    pinch.index_pinch_ratio = 0.21;
    pinch.middle_pinch_ratio = 0.72;

    fsm.update(t0, Some(&open), Some([400.0, 300.0]), false);
    fsm.update(t0 + Duration::from_millis(10), Some(&pinch), Some([400.0, 300.0]), false);
    let out = fsm.update(t0 + Duration::from_millis(50), Some(&pinch), Some([400.0, 300.0]), false);
    assert_eq!(out.state, GestureState::LeftPinchHold);
    assert_eq!(out.actions, vec![PointerAction::LeftDown]);

    // Move > 12 px immediately breaks lock into DragActive
    let out = fsm.update(t0 + Duration::from_millis(80), Some(&pinch), Some([420.0, 305.0]), false);
    assert_eq!(out.state, GestureState::DragActive);
    assert_eq!(out.actions, vec![PointerAction::MoveAbs { x: 420, y: 305 }]);

    // Continue dragging
    let out = fsm.update(t0 + Duration::from_millis(110), Some(&pinch), Some([460.0, 340.0]), false);
    assert_eq!(out.state, GestureState::DragActive);
    assert_eq!(out.actions, vec![PointerAction::MoveAbs { x: 460, y: 340 }]);

    // Release ends drag
    let out = fsm.update(t0 + Duration::from_millis(140), Some(&open), Some([460.0, 340.0]), false);
    assert_eq!(out.state, GestureState::Move);
    assert_eq!(out.actions, vec![PointerAction::LeftUp]);

    // Also verify held > 180 ms lowers breakaway threshold to > 6 px
    let t1 = t0 + Duration::from_millis(400);
    fsm.update(t1, Some(&pinch), Some([460.0, 340.0]), false);
    fsm.update(t1 + Duration::from_millis(40), Some(&pinch), Some([460.0, 340.0]), false);
    let out = fsm.update(t1 + Duration::from_millis(230), Some(&pinch), Some([468.0, 340.0]), false);
    assert_eq!(out.state, GestureState::DragActive);
    assert_eq!(out.actions, vec![PointerAction::MoveAbs { x: 468, y: 340 }]);
}

#[test]
fn middle_pinch_emits_single_right_click_until_released() {
    let mut fsm = GestureFsm::new(GestureParams::default());
    let t0 = Instant::now();
    let open = make_open_palm_features();
    let mut mid_pinch = make_open_palm_features();
    mid_pinch.middle_pinch_ratio = 0.20;
    mid_pinch.index_pinch_ratio = 0.72;

    fsm.update(t0, Some(&open), Some([300.0, 300.0]), false);
    fsm.update(t0 + Duration::from_millis(10), Some(&mid_pinch), Some([300.0, 300.0]), false);
    let out = fsm.update(t0 + Duration::from_millis(60), Some(&mid_pinch), Some([300.0, 300.0]), false);
    assert_eq!(out.state, GestureState::RightPinch);
    assert_eq!(out.actions, vec![PointerAction::RightClick]);

    // Holding middle pinch does not repeat RightClick
    let out = fsm.update(t0 + Duration::from_millis(200), Some(&mid_pinch), Some([305.0, 305.0]), false);
    assert_eq!(out.state, GestureState::RightPinch);
    assert!(out.actions.is_empty());

    // Release and wait > 220 ms cooldown, then re-pinch
    let out = fsm.update(t0 + Duration::from_millis(230), Some(&open), Some([305.0, 305.0]), false);
    assert_eq!(out.state, GestureState::Move);

    fsm.update(t0 + Duration::from_millis(470), Some(&mid_pinch), Some([305.0, 305.0]), false);
    let out = fsm.update(t0 + Duration::from_millis(520), Some(&mid_pinch), Some([305.0, 305.0]), false);
    assert_eq!(out.state, GestureState::RightPinch);
    assert_eq!(out.actions, vec![PointerAction::RightClick]);
}

#[test]
fn closing_palm_into_fist_pauses_without_false_clicks_and_resumes_cleanly() {
    let mut fsm = GestureFsm::new(GestureParams::default());
    let t0 = Instant::now();
    let open = make_open_palm_features();
    let fist = make_fist_features();

    fsm.update(t0, Some(&open), Some([500.0, 500.0]), false);

    // Simulate intermediate fist-closing frames where index approaches thumb AND ring/pinky curl
    let mut closing = make_open_palm_features();
    closing.index_pinch_ratio = 0.24;
    closing.middle_pinch_ratio = 0.35;
    closing.ring_pinky_curled = true;
    closing.curled_count = 3;
    closing.is_open_palm_pose = false;
    let out = fsm.update(t0 + Duration::from_millis(20), Some(&closing), Some([505.0, 505.0]), false);
    assert_eq!(out.state, GestureState::Move);
    assert!(out.actions.is_empty());

    // Full fist held for >= 80 ms enters PausedByFist with zero clicks
    let out = fsm.update(t0 + Duration::from_millis(50), Some(&fist), Some([510.0, 510.0]), false);
    assert_eq!(out.state, GestureState::Move);
    assert!(out.actions.is_empty());

    let out = fsm.update(t0 + Duration::from_millis(140), Some(&fist), Some([520.0, 520.0]), false);
    assert_eq!(out.state, GestureState::PausedByFist);
    assert!(out.actions.is_empty());

    // Moving fist does not move cursor
    let out = fsm.update(t0 + Duration::from_millis(200), Some(&fist), Some([700.0, 700.0]), false);
    assert_eq!(out.state, GestureState::PausedByFist);
    assert!(out.actions.is_empty());

    // Opening palm for >= 60 ms resumes Move with filter reset
    fsm.update(t0 + Duration::from_millis(220), Some(&open), Some([720.0, 720.0]), false);
    let out = fsm.update(t0 + Duration::from_millis(290), Some(&open), Some([720.0, 720.0]), false);
    assert_eq!(out.state, GestureState::Move);
    assert!(out.should_reset_filter);
}

#[test]
fn active_drag_releases_left_button_on_every_pause_or_loss_path() {
    let t0 = Instant::now();
    let open = make_open_palm_features();
    let mut pinch = make_open_palm_features();
    pinch.index_pinch_ratio = 0.20;
    pinch.middle_pinch_ratio = 0.70;

    let setup_drag = || {
        let mut fsm = GestureFsm::new(GestureParams::default());
        fsm.update(t0, Some(&open), Some([200.0, 200.0]), false);
        fsm.update(t0 + Duration::from_millis(10), Some(&pinch), Some([200.0, 200.0]), false);
        fsm.update(t0 + Duration::from_millis(50), Some(&pinch), Some([200.0, 200.0]), false);
        let out = fsm.update(t0 + Duration::from_millis(80), Some(&pinch), Some([230.0, 200.0]), false);
        assert_eq!(out.state, GestureState::DragActive);
        assert!(fsm.is_left_held());
        fsm
    };

    // (a) Hand lost
    let mut fsm = setup_drag();
    let out = fsm.update(t0 + Duration::from_millis(110), None, None, false);
    assert_eq!(out.state, GestureState::NoHand);
    assert_eq!(out.actions, vec![PointerAction::LeftUp]);
    assert!(!fsm.is_left_held());

    // (b) Soft margin exit
    let mut fsm = setup_drag();
    let mut outside = pinch;
    outside.is_in_soft_margin = false;
    let out = fsm.update(t0 + Duration::from_millis(110), Some(&outside), Some([10.0, 200.0]), false);
    assert_eq!(out.state, GestureState::NoHand);
    assert_eq!(out.actions, vec![PointerAction::LeftUp]);
    assert!(!fsm.is_left_held());

    // (c) Hotkey pause
    let mut fsm = setup_drag();
    let out = fsm.update(t0 + Duration::from_millis(110), Some(&pinch), Some([235.0, 200.0]), true);
    assert_eq!(out.state, GestureState::PausedByHotkey);
    assert_eq!(out.actions, vec![PointerAction::LeftUp]);
    assert!(!fsm.is_left_held());

    // (d) Closed fist
    let mut fsm = setup_drag();
    let fist = make_fist_features();
    fsm.update(t0 + Duration::from_millis(110), Some(&fist), Some([235.0, 200.0]), false);
    let out = fsm.update(t0 + Duration::from_millis(200), Some(&fist), Some([235.0, 200.0]), false);
    assert_eq!(out.state, GestureState::PausedByFist);
    assert_eq!(out.actions, vec![PointerAction::LeftUp]);
    assert!(!fsm.is_left_held());
}
