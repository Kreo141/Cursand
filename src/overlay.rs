use std::fmt::Write;

use anyhow::{anyhow, Result};
use minifb::{Key, KeyRepeat, Window, WindowOptions};

use crate::control::features::HandFeatures;
use crate::control::gesture_fsm::GestureState;
use crate::hotkey::ControlFlags;
use crate::vision::HandObservation;

const HAND_CONNECTIONS: &[(usize, usize)] = &[
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (5, 9),
    (9, 13),
    (13, 17),
];

pub struct OverlayFrameData<'a> {
    pub rgb: &'a [u8],
    pub frame_w: u32,
    pub frame_h: u32,
    pub mirror_x: bool,
    pub effective_box: [f32; 4],
    pub soft_margin: f32,
    pub obs: Option<&'a HandObservation>,
    pub features: Option<&'a HandFeatures>,
    pub state: GestureState,
    pub fps: f64,
    pub p95_latency_ms: f64,
    pub low_light: bool,
    pub mean_luma: f32,
}

pub struct DebugOverlay {
    window: Window,
    buffer: Vec<u32>,
    hud_line: String,
    width: usize,
    height: usize,
}

impl DebugOverlay {
    pub fn new(width: usize, height: usize) -> Result<Self> {
        let mut window = Window::new(
            "Cursand Debug Overlay",
            width,
            height,
            WindowOptions {
                resize: false,
                ..WindowOptions::default()
            },
        )
        .map_err(|e| anyhow!("failed to create debug overlay window: {e}"))?;
        window.set_target_fps(0);

        Ok(Self {
            window,
            buffer: vec![0u32; width * height],
            hud_line: String::with_capacity(128),
            width,
            height,
        })
    }

    /// Render the current frame and poll window exit/pause keys.
    /// Returns `false` when the user closes the window or presses Esc/q.
    pub fn render_and_poll(&mut self, data: &OverlayFrameData<'_>, flags: &ControlFlags) -> bool {
        render_overlay_frame(&mut self.buffer, self.width, self.height, data, &mut self.hud_line);

        if let Err(err) = self
            .window
            .update_with_buffer(&self.buffer, self.width, self.height)
        {
            tracing::warn!(error = %err, "debug overlay update failed");
            flags.request_exit();
            return false;
        }

        if !self.window.is_open()
            || self.window.is_key_down(Key::Escape)
            || self.window.is_key_down(Key::Q)
        {
            flags.request_exit();
            return false;
        }

        if self.window.is_key_pressed(Key::P, KeyRepeat::No) {
            let now_paused = flags.toggle_paused();
            tracing::info!(paused = now_paused, "debug overlay pause key toggled");
        }

        true
    }
}

pub fn render_overlay_frame(
    buf: &mut [u32],
    buf_w: usize,
    buf_h: usize,
    data: &OverlayFrameData<'_>,
    hud_scratch: &mut String,
) {
    blit_rgb24(buf, buf_w, buf_h, data.rgb, data.frame_w, data.frame_h, data.mirror_x);

    // Soft outer boundary margin
    let m = data.soft_margin.clamp(0.0, 0.45);
    let mx1 = (m * buf_w as f32).round() as i32;
    let my1 = (m * buf_h as f32).round() as i32;
    let mx2 = ((1.0 - m) * buf_w as f32).round() as i32;
    let my2 = ((1.0 - m) * buf_h as f32).round() as i32;
    draw_rect(buf, buf_w, buf_h, mx1, my1, mx2, my2, 0x00555555, 1);

    // Effective active box
    let [bx1, by1, bx2, by2] = data.effective_box;
    let rx1 = (bx1 * buf_w as f32).round() as i32;
    let ry1 = (by1 * buf_h as f32).round() as i32;
    let rx2 = (bx2 * buf_w as f32).round() as i32;
    let ry2 = (by2 * buf_h as f32).round() as i32;
    draw_rect(buf, buf_w, buf_h, rx1, ry1, rx2, ry2, 0x0000E5FF, 2);

    let state_color = state_color(data.state);

    if let Some(obs) = data.obs {
        let map_x = |nx: f32| -> i32 {
            let x = if data.mirror_x { 1.0 - nx } else { nx };
            (x * buf_w as f32).round() as i32
        };
        let map_y = |ny: f32| -> i32 { (ny * buf_h as f32).round() as i32 };

        for &(a, b) in HAND_CONNECTIONS {
            let ax = map_x(obs.landmarks_norm[a][0]);
            let ay = map_y(obs.landmarks_norm[a][1]);
            let bx = map_x(obs.landmarks_norm[b][0]);
            let by = map_y(obs.landmarks_norm[b][1]);
            draw_line(buf, buf_w, buf_h, ax, ay, bx, by, 0x00D0D0D0);
        }

        let is_left_pinch = matches!(
            data.state,
            GestureState::LeftPinchHold | GestureState::DragActive
        );
        let is_right_pinch = matches!(data.state, GestureState::RightPinch);

        for (idx, lm) in obs.landmarks_norm.iter().enumerate() {
            let x = map_x(lm[0]);
            let y = map_y(lm[1]);
            let color = match idx {
                4 | 8 if is_left_pinch => 0x00FFD600,
                4 | 12 if is_right_pinch => 0x00FF40FF,
                4 | 8 | 12 | 16 | 20 => 0x0040C4FF,
                _ => 0x00FFFFFF,
            };
            let radius = if matches!(idx, 4 | 8 | 12) { 4 } else { 3 };
            draw_circle(buf, buf_w, buf_h, x, y, radius, color);
        }

        if let Some(f) = data.features {
            let cx = map_x(f.palm_centroid_norm[0]);
            let cy = map_y(f.palm_centroid_norm[1]);
            draw_crosshair(buf, buf_w, buf_h, cx, cy, 9, state_color);
        }
    }

    // Dark top HUD banner
    let banner_h = if data.low_light { 44 } else { 32 };
    darken_rect(buf, buf_w, buf_h, 0, 0, buf_w, banner_h);

    hud_scratch.clear();
    let _ = write!(
        hud_scratch,
        "STATE:{}  FPS:{:.1}  P95:{:.1}MS",
        state_label(data.state),
        data.fps,
        data.p95_latency_ms
    );
    draw_text(buf, buf_w, buf_h, 8, 6, hud_scratch, state_color);

    hud_scratch.clear();
    if let Some(f) = data.features {
        let _ = write!(
            hud_scratch,
            "IDX:{:.2}  MID:{:.2}  EXT:{}  LUMA:{:.0}",
            f.index_pinch_ratio, f.middle_pinch_ratio, f.extended_count, data.mean_luma
        );
    } else {
        let _ = write!(
            hud_scratch,
            "IDX:--  MID:--  EXT:0  LUMA:{:.0}",
            data.mean_luma
        );
    }
    draw_text(buf, buf_w, buf_h, 8, 18, hud_scratch, 0x00E0E0E0);

    if data.low_light {
        draw_text(
            buf,
            buf_w,
            buf_h,
            8,
            30,
            "LOW LIGHT WARNING - IMPROVE LIGHTING",
            0x00FF5252,
        );
    }
}

fn state_label(state: GestureState) -> &'static str {
    match state {
        GestureState::NoHand => "NOHAND",
        GestureState::PausedByHotkey => "PAUSED_KEY",
        GestureState::PausedByFist => "PAUSED_FIST",
        GestureState::Move => "MOVE",
        GestureState::LeftPinchHold => "LEFT_HOLD",
        GestureState::DragActive => "DRAG",
        GestureState::RightPinch => "RIGHT_CLICK",
    }
}

fn state_color(state: GestureState) -> u32 {
    match state {
        GestureState::Move => 0x0000E676,
        GestureState::LeftPinchHold => 0x00FFD600,
        GestureState::DragActive => 0x00FF9100,
        GestureState::RightPinch => 0x00FF40FF,
        GestureState::PausedByFist | GestureState::PausedByHotkey => 0x00FF5252,
        GestureState::NoHand => 0x00B0BEC5,
    }
}

pub fn blit_rgb24(
    dst: &mut [u32],
    dst_w: usize,
    dst_h: usize,
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    mirror_x: bool,
) {
    let sw = src_w as usize;
    let sh = src_h as usize;
    if sw == 0 || sh == 0 || src_rgb.len() < sw * sh * 3 {
        dst.fill(0);
        return;
    }

    let copy_w = dst_w.min(sw);
    let copy_h = dst_h.min(sh);
    for y in 0..copy_h {
        let src_row = y * sw * 3;
        let dst_row = y * dst_w;
        for x in 0..copy_w {
            let sx = if mirror_x { sw - 1 - x } else { x };
            let i = src_row + sx * 3;
            let r = src_rgb[i] as u32;
            let g = src_rgb[i + 1] as u32;
            let b = src_rgb[i + 2] as u32;
            dst[dst_row + x] = (r << 16) | (g << 8) | b;
        }
    }
}

#[inline]
fn set_pixel(buf: &mut [u32], w: usize, h: usize, x: i32, y: i32, color: u32) {
    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
        buf[y as usize * w + x as usize] = color;
    }
}

fn darken_rect(buf: &mut [u32], w: usize, h: usize, x1: usize, y1: usize, x2: usize, y2: usize) {
    for y in y1..y2.min(h) {
        let row = y * w;
        for x in x1..x2.min(w) {
            let px = buf[row + x];
            let r = ((px >> 16) & 0xFF) / 3;
            let g = ((px >> 8) & 0xFF) / 3;
            let b = (px & 0xFF) / 3;
            buf[row + x] = (r << 16) | (g << 8) | b;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_rect(
    buf: &mut [u32],
    w: usize,
    h: usize,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    color: u32,
    thickness: i32,
) {
    for t in 0..thickness {
        let lx1 = x1 + t;
        let ly1 = y1 + t;
        let lx2 = x2 - t;
        let ly2 = y2 - t;
        draw_line(buf, w, h, lx1, ly1, lx2, ly1, color);
        draw_line(buf, w, h, lx2, ly1, lx2, ly2, color);
        draw_line(buf, w, h, lx2, ly2, lx1, ly2, color);
        draw_line(buf, w, h, lx1, ly2, lx1, ly1, color);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_line(
    buf: &mut [u32],
    w: usize,
    h: usize,
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    color: u32,
) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;

    loop {
        set_pixel(buf, w, h, x0, y0, color);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn draw_circle(buf: &mut [u32], w: usize, h: usize, cx: i32, cy: i32, radius: i32, color: u32) {
    let r2 = radius * radius;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= r2 {
                set_pixel(buf, w, h, cx + dx, cy + dy, color);
            }
        }
    }
}

fn draw_crosshair(
    buf: &mut [u32],
    w: usize,
    h: usize,
    cx: i32,
    cy: i32,
    half_len: i32,
    color: u32,
) {
    draw_line(buf, w, h, cx - half_len, cy, cx + half_len, cy, color);
    draw_line(buf, w, h, cx, cy - half_len, cx, cy + half_len, color);
    draw_circle(buf, w, h, cx, cy, 3, color);
}

/// Draw uppercase ASCII text using a compact 5x7 bitmap font (1px spacing -> 6px advance).
pub fn draw_text(buf: &mut [u32], w: usize, h: usize, x: i32, y: i32, text: &str, color: u32) {
    let mut cursor_x = x;
    for ch in text.chars() {
        let glyph = glyph_5x7(ch.to_ascii_uppercase());
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    set_pixel(buf, w, h, cursor_x + col as i32, y + row as i32, color);
                }
            }
        }
        cursor_x += 6;
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        _ => [0x00; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blit_mirrors_pixels_and_clamps_draw_primitives() {
        // 4x2 image: left pixel red, right pixel blue on row 0
        let mut src = vec![0u8; 4 * 2 * 3];
        src[0] = 255; // (0,0) red
        src[9] = 0;
        src[11] = 255; // (3,0) blue

        let mut buf = vec![0u32; 4 * 2];
        blit_rgb24(&mut buf, 4, 2, &src, 4, 2, true);
        assert_eq!(buf[0], 0x000000FF); // mirrored left is blue
        assert_eq!(buf[3], 0x00FF0000); // mirrored right is red

        // Out-of-bounds drawing must not panic
        draw_rect(&mut buf, 4, 2, -5, -5, 10, 10, 0x00FFFFFF, 2);
        draw_text(&mut buf, 4, 2, 0, 0, "MOVE:30", 0x0000FF00);
    }

    #[test]
    fn render_overlay_frame_draws_hud_and_box_without_allocating() {
        let (w, h) = (320, 240);
        let rgb = vec![128u8; w * h * 3];
        let mut buf = vec![0u32; w * h];
        let mut hud = String::with_capacity(128);
        let data = OverlayFrameData {
            rgb: &rgb,
            frame_w: w as u32,
            frame_h: h as u32,
            mirror_x: true,
            effective_box: [0.2, 0.2, 0.8, 0.8],
            soft_margin: 0.03,
            obs: None,
            features: None,
            state: GestureState::NoHand,
            fps: 30.0,
            p95_latency_ms: 18.4,
            low_light: true,
            mean_luma: 22.0,
        };
        render_overlay_frame(&mut buf, w, h, &data, &mut hud);
        assert!(buf.iter().any(|&px| px == 0x0000E5FF));
        assert!(buf.iter().any(|&px| px == 0x00FF5252));
    }
}
