pub mod features;
pub mod gesture_fsm;
pub mod mapper;
pub mod one_euro;

use std::time::Instant;

use crate::config::AppConfig;
use crate::input::PointerAction;
use crate::vision::HandObservation;

use features::{extract_features_with_thresholds, FeatureThresholds, HandFeatures};
use gesture_fsm::{GestureFsm, GestureParams, GestureState};
use mapper::{CoordinateMapper, MonitorRect};
use one_euro::{CursorDeadzone, OneEuroFilter2D};

#[derive(Debug, Clone)]
pub struct ControllerOutput {
    pub state: GestureState,
    pub actions: Vec<PointerAction>,
    pub features: Option<HandFeatures>,
    pub cursor_px: Option<[f32; 2]>,
}

/// Integrated cursor controller combining feature extraction, coordinate mapping,
/// One Euro smoothing, deadzone, and the gesture state machine.
pub struct CursorController {
    mapper: CoordinateMapper,
    filter: OneEuroFilter2D,
    deadzone: CursorDeadzone,
    feature_thresholds: FeatureThresholds,
    fsm: GestureFsm,
}

impl CursorController {
    pub fn new(cfg: &AppConfig, target: MonitorRect) -> Self {
        let mapper = CoordinateMapper::new(
            cfg.control.active_box,
            cfg.camera.mirror_x,
            cfg.camera.width,
            cfg.camera.height,
            target,
        );
        let filter = OneEuroFilter2D::new(
            cfg.control.one_euro_min_cutoff,
            cfg.control.one_euro_beta,
            cfg.control.one_euro_d_cutoff,
        );
        let deadzone = CursorDeadzone::new(cfg.control.deadzone_px);
        let feature_thresholds = FeatureThresholds::from(&cfg.control);
        let fsm = GestureFsm::new(GestureParams::from(&cfg.control));
        Self {
            mapper,
            filter,
            deadzone,
            feature_thresholds,
            fsm,
        }
    }

    pub fn effective_box(&self) -> [f32; 4] {
        self.mapper.effective_box()
    }

    pub fn state(&self) -> GestureState {
        self.fsm.state()
    }

    pub fn update(
        &mut self,
        now: Instant,
        obs: Option<&HandObservation>,
        frame_w: u32,
        frame_h: u32,
        hotkey_paused: bool,
    ) -> ControllerOutput {
        let aspect = frame_w.max(1) as f32 / frame_h.max(1) as f32;
        let features = obs.map(|o| {
            extract_features_with_thresholds(&o.landmarks_norm, aspect, &self.feature_thresholds)
        });

        // Ensure filter history is fresh whenever resuming from any paused/lost state.
        if matches!(
            self.fsm.state(),
            GestureState::NoHand | GestureState::PausedByHotkey | GestureState::PausedByFist
        ) {
            self.filter.reset();
            self.deadzone.reset();
        }

        let mapped_px = features.as_ref().map(|f| {
            let norm = self.mapper.map_to_norm(f.palm_centroid_norm);
            let smoothed = self.filter.filter(norm, now);
            let screen_px = self.mapper.norm_to_screen_px(smoothed);
            self.deadzone.apply(screen_px)
        });

        let mut fsm_out = self
            .fsm
            .update(now, features.as_ref(), mapped_px, hotkey_paused);

        if matches!(
            fsm_out.state,
            GestureState::NoHand | GestureState::PausedByHotkey | GestureState::PausedByFist
        ) {
            self.filter.reset();
            self.deadzone.reset();
        } else if fsm_out.should_reset_filter {
            if let Some(ref f) = features {
                self.filter.reset();
                self.deadzone.reset();
                let norm = self.mapper.map_to_norm(f.palm_centroid_norm);
                let smoothed = self.filter.filter(norm, now);
                let screen_px = self.mapper.norm_to_screen_px(smoothed);
                let snapped = self.deadzone.apply(screen_px);
                for action in &mut fsm_out.actions {
                    if let PointerAction::MoveAbs { x, y } = action {
                        *x = snapped[0].round() as i32;
                        *y = snapped[1].round() as i32;
                    }
                }
            }
        }

        ControllerOutput {
            state: fsm_out.state,
            actions: fsm_out.actions,
            features,
            cursor_px: mapped_px,
        }
    }
}
