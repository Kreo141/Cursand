use std::time::{Duration, Instant};

use crate::config::ControlConfig;
use crate::input::PointerAction;

use super::features::{dist2, HandFeatures};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GestureState {
    NoHand,
    PausedByHotkey,
    PausedByFist,
    Move,
    LeftPinchHold,
    DragActive,
    RightPinch,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GestureParams {
    pub pinch_enter_ratio: f32,
    pub pinch_exit_ratio: f32,
    pub pinch_disambiguation_margin: f32,
    pub pinch_approach_ratio: f32,
    pub pinch_approach_freeze_px: f32,
    pub index_pinch_confirm_ms: u64,
    pub index_pinch_cooldown_ms: u64,
    pub middle_pinch_confirm_ms: u64,
    pub middle_pinch_cooldown_ms: u64,
    pub fist_enter_confirm_ms: u64,
    pub fist_exit_confirm_ms: u64,
    pub post_fist_move_delay_ms: u64,
    pub drag_breakaway_px: f32,
    pub drag_hold_breakaway_px: f32,
    pub drag_hold_ms: u64,
}

impl Default for GestureParams {
    fn default() -> Self {
        Self {
            pinch_enter_ratio: 0.28,
            pinch_exit_ratio: 0.38,
            pinch_disambiguation_margin: 0.07,
            pinch_approach_ratio: 0.42,
            pinch_approach_freeze_px: 10.0,
            index_pinch_confirm_ms: 35,
            index_pinch_cooldown_ms: 160,
            middle_pinch_confirm_ms: 45,
            middle_pinch_cooldown_ms: 220,
            fist_enter_confirm_ms: 80,
            fist_exit_confirm_ms: 60,
            post_fist_move_delay_ms: 30,
            drag_breakaway_px: 12.0,
            drag_hold_breakaway_px: 6.0,
            drag_hold_ms: 180,
        }
    }
}

impl From<&ControlConfig> for GestureParams {
    fn from(cfg: &ControlConfig) -> Self {
        Self {
            pinch_enter_ratio: cfg.pinch_enter_ratio,
            pinch_exit_ratio: cfg.pinch_exit_ratio,
            pinch_disambiguation_margin: cfg.pinch_disambiguation_margin,
            pinch_approach_ratio: cfg.pinch_approach_ratio,
            pinch_approach_freeze_px: cfg.pinch_approach_freeze_px,
            index_pinch_confirm_ms: cfg.index_pinch_confirm_ms,
            index_pinch_cooldown_ms: cfg.index_pinch_cooldown_ms,
            middle_pinch_confirm_ms: cfg.middle_pinch_confirm_ms,
            middle_pinch_cooldown_ms: cfg.middle_pinch_cooldown_ms,
            fist_enter_confirm_ms: cfg.fist_enter_confirm_ms,
            fist_exit_confirm_ms: cfg.fist_exit_confirm_ms,
            post_fist_move_delay_ms: cfg.post_fist_move_delay_ms,
            drag_breakaway_px: cfg.drag_breakaway_px,
            drag_hold_breakaway_px: cfg.drag_hold_breakaway_px,
            drag_hold_ms: cfg.drag_hold_ms,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FsmStepOutput {
    pub state: GestureState,
    pub actions: Vec<PointerAction>,
    pub should_reset_filter: bool,
}

pub struct GestureFsm {
    params: GestureParams,
    state: GestureState,
    left_held: bool,
    idx_confirm_since: Option<Instant>,
    mid_confirm_since: Option<Instant>,
    fist_enter_since: Option<Instant>,
    fist_exit_since: Option<Instant>,
    pinch_down_at: Option<Instant>,
    lock_pos_px: Option<[f32; 2]>,
    last_emitted_px: Option<[f32; 2]>,
    index_cooldown_until: Option<Instant>,
    middle_cooldown_until: Option<Instant>,
    move_suppress_until: Option<Instant>,
}

impl GestureFsm {
    pub fn new(params: GestureParams) -> Self {
        Self {
            params,
            state: GestureState::NoHand,
            left_held: false,
            idx_confirm_since: None,
            mid_confirm_since: None,
            fist_enter_since: None,
            fist_exit_since: None,
            pinch_down_at: None,
            lock_pos_px: None,
            last_emitted_px: None,
            index_cooldown_until: None,
            middle_cooldown_until: None,
            move_suppress_until: None,
        }
    }

    pub fn state(&self) -> GestureState {
        self.state
    }

    pub fn is_left_held(&self) -> bool {
        self.left_held
    }

    pub fn update(
        &mut self,
        now: Instant,
        features: Option<&HandFeatures>,
        mapped_px: Option<[f32; 2]>,
        hotkey_paused: bool,
    ) -> FsmStepOutput {
        let mut actions = Vec::new();
        let mut should_reset_filter = false;

        if hotkey_paused {
            self.release_left_if_held(&mut actions);
            self.clear_timers();
            self.state = GestureState::PausedByHotkey;
            return FsmStepOutput {
                state: self.state,
                actions,
                should_reset_filter,
            };
        }

        let Some(f) = features.filter(|f| f.is_in_soft_margin) else {
            self.release_left_if_held(&mut actions);
            self.clear_timers();
            self.state = GestureState::NoHand;
            return FsmStepOutput {
                state: self.state,
                actions,
                should_reset_filter,
            };
        };

        match self.state {
            GestureState::NoHand | GestureState::PausedByHotkey => {
                if f.is_fist_pose {
                    self.state = GestureState::PausedByFist;
                } else if f.is_open_palm_pose {
                    self.state = GestureState::Move;
                    should_reset_filter = true;
                    if let Some(px) = mapped_px {
                        self.emit_move(&mut actions, px);
                    }
                }
            }
            GestureState::PausedByFist => {
                if f.open_resume_count >= 2 {
                    if timer_elapsed(
                        &mut self.fist_exit_since,
                        now,
                        self.params.fist_exit_confirm_ms,
                    ) {
                        self.clear_timers();
                        self.state = GestureState::Move;
                        self.move_suppress_until =
                            Some(now + Duration::from_millis(self.params.post_fist_move_delay_ms));
                        should_reset_filter = true;
                    }
                } else {
                    self.fist_exit_since = None;
                }
            }
            GestureState::Move => {
                // 1. Closed fist takes priority over pinch transitions to avoid false clicks.
                if f.is_fist_pose {
                    self.idx_confirm_since = None;
                    self.mid_confirm_since = None;
                    if timer_elapsed(
                        &mut self.fist_enter_since,
                        now,
                        self.params.fist_enter_confirm_ms,
                    ) {
                        self.clear_timers();
                        self.state = GestureState::PausedByFist;
                        return FsmStepOutput {
                            state: self.state,
                            actions,
                            should_reset_filter,
                        };
                    }
                } else {
                    self.fist_enter_since = None;
                }

                // 2. Index pinch -> LeftDown -> LeftPinchHold.
                let idx_cooldown_ready = self.index_cooldown_until.is_none_or(|until| now >= until);
                let idx_eligible = idx_cooldown_ready
                    && !f.is_fist_pose
                    && !f.ring_pinky_curled
                    && f.index_pinch_ratio < self.params.pinch_enter_ratio
                    && f.index_pinch_ratio
                        < f.middle_pinch_ratio - self.params.pinch_disambiguation_margin;

                if idx_eligible {
                    if timer_elapsed(
                        &mut self.idx_confirm_since,
                        now,
                        self.params.index_pinch_confirm_ms,
                    ) {
                        self.idx_confirm_since = None;
                        self.mid_confirm_since = None;
                        self.lock_pos_px = mapped_px.or(self.last_emitted_px);
                        self.pinch_down_at = Some(now);
                        self.press_left(&mut actions);
                        self.state = GestureState::LeftPinchHold;
                        return FsmStepOutput {
                            state: self.state,
                            actions,
                            should_reset_filter,
                        };
                    }
                } else {
                    self.idx_confirm_since = None;
                }

                // 3. Middle pinch -> single RightClick -> RightPinch.
                let mid_cooldown_ready = self.middle_cooldown_until.is_none_or(|until| now >= until);
                let mid_eligible = mid_cooldown_ready
                    && !f.is_fist_pose
                    && !f.ring_pinky_curled
                    && f.middle_pinch_ratio < self.params.pinch_enter_ratio
                    && f.middle_pinch_ratio
                        < f.index_pinch_ratio - self.params.pinch_disambiguation_margin;

                if mid_eligible {
                    if timer_elapsed(
                        &mut self.mid_confirm_since,
                        now,
                        self.params.middle_pinch_confirm_ms,
                    ) {
                        self.idx_confirm_since = None;
                        self.mid_confirm_since = None;
                        actions.push(PointerAction::RightClick);
                        self.state = GestureState::RightPinch;
                        return FsmStepOutput {
                            state: self.state,
                            actions,
                            should_reset_filter,
                        };
                    }
                } else {
                    self.mid_confirm_since = None;
                }

                // 4. Open-palm cursor movement (with approach freeze to prevent click drift).
                let move_allowed = f.is_open_palm_pose
                    && self.move_suppress_until.is_none_or(|until| now >= until)
                    && self.idx_confirm_since.is_none()
                    && self.mid_confirm_since.is_none()
                    && self.fist_enter_since.is_none();

                if move_allowed {
                    if let Some(px) = mapped_px {
                        let approaching_pinch = f
                            .index_pinch_ratio
                            .min(f.middle_pinch_ratio)
                            < self.params.pinch_approach_ratio;
                        let within_freeze = self.last_emitted_px.is_some_and(|prev| {
                            dist2(px, prev) < self.params.pinch_approach_freeze_px
                        });
                        if !(approaching_pinch && within_freeze) {
                            self.emit_move(&mut actions, px);
                        }
                    }
                }
            }
            GestureState::LeftPinchHold => {
                if self.check_fist_pause(now, f, &mut actions) {
                    return FsmStepOutput {
                        state: self.state,
                        actions,
                        should_reset_filter,
                    };
                }
                if f.index_pinch_ratio > self.params.pinch_exit_ratio {
                    self.release_left_if_held(&mut actions);
                    self.index_cooldown_until =
                        Some(now + Duration::from_millis(self.params.index_pinch_cooldown_ms));
                    self.pinch_down_at = None;
                    self.lock_pos_px = None;
                    self.state = GestureState::Move;
                } else if let (Some(px), Some(lock_pos), Some(down_at)) =
                    (mapped_px, self.lock_pos_px, self.pinch_down_at)
                {
                    let delta = dist2(px, lock_pos);
                    let held = now.saturating_duration_since(down_at);
                    let fast_breakaway = delta > self.params.drag_breakaway_px;
                    let held_breakaway = held
                        >= Duration::from_millis(self.params.drag_hold_ms)
                        && delta > self.params.drag_hold_breakaway_px;
                    if fast_breakaway || held_breakaway {
                        self.state = GestureState::DragActive;
                        self.emit_move(&mut actions, px);
                    }
                }
            }
            GestureState::DragActive => {
                if self.check_fist_pause(now, f, &mut actions) {
                    return FsmStepOutput {
                        state: self.state,
                        actions,
                        should_reset_filter,
                    };
                }
                if f.index_pinch_ratio > self.params.pinch_exit_ratio {
                    self.release_left_if_held(&mut actions);
                    self.index_cooldown_until =
                        Some(now + Duration::from_millis(self.params.index_pinch_cooldown_ms));
                    self.pinch_down_at = None;
                    self.lock_pos_px = None;
                    self.state = GestureState::Move;
                } else if let Some(px) = mapped_px {
                    self.emit_move(&mut actions, px);
                }
            }
            GestureState::RightPinch => {
                if self.check_fist_pause(now, f, &mut actions) {
                    return FsmStepOutput {
                        state: self.state,
                        actions,
                        should_reset_filter,
                    };
                }
                if f.middle_pinch_ratio > self.params.pinch_exit_ratio {
                    self.middle_cooldown_until =
                        Some(now + Duration::from_millis(self.params.middle_pinch_cooldown_ms));
                    self.state = GestureState::Move;
                }
            }
        }

        FsmStepOutput {
            state: self.state,
            actions,
            should_reset_filter,
        }
    }

    fn check_fist_pause(
        &mut self,
        now: Instant,
        f: &HandFeatures,
        actions: &mut Vec<PointerAction>,
    ) -> bool {
        if f.is_fist_pose {
            if timer_elapsed(
                &mut self.fist_enter_since,
                now,
                self.params.fist_enter_confirm_ms,
            ) {
                self.release_left_if_held(actions);
                self.clear_timers();
                self.state = GestureState::PausedByFist;
                return true;
            }
        } else {
            self.fist_enter_since = None;
        }
        false
    }

    fn press_left(&mut self, actions: &mut Vec<PointerAction>) {
        if !self.left_held {
            self.left_held = true;
            actions.push(PointerAction::LeftDown);
        }
    }

    fn release_left_if_held(&mut self, actions: &mut Vec<PointerAction>) {
        if self.left_held {
            self.left_held = false;
            actions.push(PointerAction::LeftUp);
        }
    }

    fn emit_move(&mut self, actions: &mut Vec<PointerAction>, px: [f32; 2]) {
        self.last_emitted_px = Some(px);
        actions.push(PointerAction::MoveAbs {
            x: px[0].round() as i32,
            y: px[1].round() as i32,
        });
    }

    fn clear_timers(&mut self) {
        self.idx_confirm_since = None;
        self.mid_confirm_since = None;
        self.fist_enter_since = None;
        self.fist_exit_since = None;
        self.pinch_down_at = None;
        self.lock_pos_px = None;
        self.last_emitted_px = None;
    }
}

fn timer_elapsed(slot: &mut Option<Instant>, now: Instant, threshold_ms: u64) -> bool {
    let start = *slot.get_or_insert(now);
    now.saturating_duration_since(start) >= Duration::from_millis(threshold_ms)
}
