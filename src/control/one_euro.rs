use std::f32::consts::PI;
use std::time::Instant;

use super::features::dist2;

/// 1D One Euro Filter (Casiez et al.) for adaptive low-latency smoothing.
#[derive(Debug, Clone, Copy)]
pub struct OneEuroFilter1D {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
}

impl OneEuroFilter1D {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff: min_cutoff.max(1e-3),
            beta: beta.max(0.0),
            d_cutoff: d_cutoff.max(1e-3),
            x_prev: None,
            dx_prev: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.x_prev = None;
        self.dx_prev = 0.0;
    }

    pub fn filter(&mut self, x: f32, dt_secs: f32) -> f32 {
        let Some(x_prev) = self.x_prev else {
            self.x_prev = Some(x);
            self.dx_prev = 0.0;
            return x;
        };

        let dt = dt_secs.max(1e-4);
        let dx = (x - x_prev) / dt;
        let alpha_d = smoothing_alpha(self.d_cutoff, dt);
        let dx_hat = low_pass(alpha_d, dx, self.dx_prev);

        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let alpha = smoothing_alpha(cutoff, dt);
        let x_hat = low_pass(alpha, x, x_prev);

        self.x_prev = Some(x_hat);
        self.dx_prev = dx_hat;
        x_hat
    }
}

#[inline]
fn smoothing_alpha(cutoff_hz: f32, dt_secs: f32) -> f32 {
    let tau = 1.0 / (2.0 * PI * cutoff_hz);
    1.0 / (1.0 + tau / dt_secs)
}

#[inline]
fn low_pass(alpha: f32, x: f32, x_prev: f32) -> f32 {
    alpha * x + (1.0 - alpha) * x_prev
}

/// 2D One Euro Filter operating on normalized `[0, 1]` screen coordinates.
#[derive(Debug, Clone)]
pub struct OneEuroFilter2D {
    x: OneEuroFilter1D,
    y: OneEuroFilter1D,
    last_ts: Option<Instant>,
}

impl OneEuroFilter2D {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            x: OneEuroFilter1D::new(min_cutoff, beta, d_cutoff),
            y: OneEuroFilter1D::new(min_cutoff, beta, d_cutoff),
            last_ts: None,
        }
    }

    pub fn reset(&mut self) {
        self.x.reset();
        self.y.reset();
        self.last_ts = None;
    }

    pub fn filter(&mut self, pos: [f32; 2], now: Instant) -> [f32; 2] {
        let dt = match self.last_ts {
            Some(prev) => now.saturating_duration_since(prev).as_secs_f32().max(1e-4),
            None => 1.0 / 30.0,
        };
        self.last_ts = Some(now);
        [self.x.filter(pos[0], dt), self.y.filter(pos[1], dt)]
    }
}

/// Post-filter spatial deadzone in screen pixels to eliminate sub-pixel hover tremor.
#[derive(Debug, Clone, Copy)]
pub struct CursorDeadzone {
    radius_px: f32,
    last_pos: Option<[f32; 2]>,
}

impl CursorDeadzone {
    pub fn new(radius_px: f32) -> Self {
        Self {
            radius_px: radius_px.max(0.0),
            last_pos: None,
        }
    }

    pub fn reset(&mut self) {
        self.last_pos = None;
    }

    pub fn apply(&mut self, pos: [f32; 2]) -> [f32; 2] {
        match self.last_pos {
            Some(prev) if dist2(pos, prev) < self.radius_px => prev,
            _ => {
                self.last_pos = Some(pos);
                pos
            }
        }
    }
}
