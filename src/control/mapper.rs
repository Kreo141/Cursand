use anyhow::{bail, Context, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitorRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub is_primary: bool,
}

impl MonitorRect {
    pub fn from_size(width: i32, height: i32) -> Self {
        Self {
            x: 0,
            y: 0,
            width: width.max(1) as u32,
            height: height.max(1) as u32,
            is_primary: true,
        }
    }
}

pub fn enumerate_monitors() -> Result<Vec<MonitorRect>> {
    #[cfg(target_os = "linux")]
    {
        use x11rb::connection::Connection;
        use x11rb::protocol::randr::ConnectionExt as _;

        let (conn, screen_num) =
            x11rb::connect(None).context("failed to connect to X11 display")?;
        let screen = &conn.setup().roots[screen_num];
        let reply = conn
            .randr_get_monitors(screen.root, true)
            .context("failed to send RandR GetMonitors")?
            .reply()
            .context("failed to read RandR GetMonitors reply")?;

        let mut monitors: Vec<MonitorRect> = reply
            .monitors
            .into_iter()
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| MonitorRect {
                x: m.x as i32,
                y: m.y as i32,
                width: m.width as u32,
                height: m.height as u32,
                is_primary: m.primary,
            })
            .collect();

        if monitors.is_empty() {
            monitors.push(MonitorRect {
                x: 0,
                y: 0,
                width: screen.width_in_pixels as u32,
                height: screen.height_in_pixels as u32,
                is_primary: true,
            });
        }
        Ok(monitors)
    }

    #[cfg(target_os = "windows")]
    {
        let displays = display_info::DisplayInfo::all()
            .map_err(|e| anyhow::anyhow!("failed to enumerate Windows displays: {e}"))?;
        let monitors: Vec<MonitorRect> = displays
            .into_iter()
            .filter(|d| d.width > 0 && d.height > 0)
            .map(|d| MonitorRect {
                x: d.x,
                y: d.y,
                width: d.width,
                height: d.height,
                is_primary: d.is_primary,
            })
            .collect();
        if monitors.is_empty() {
            bail!("no active displays detected");
        }
        Ok(monitors)
    }
}

pub fn resolve_target_rect(monitors: &[MonitorRect], selector: &str) -> Result<MonitorRect> {
    if monitors.is_empty() {
        bail!("monitor list is empty");
    }

    let trimmed = selector.trim();
    if trimmed.eq_ignore_ascii_case("primary") {
        return Ok(monitors
            .iter()
            .copied()
            .find(|m| m.is_primary)
            .unwrap_or(monitors[0]));
    }

    if trimmed.eq_ignore_ascii_case("all") {
        let min_x = monitors.iter().map(|m| m.x).min().unwrap_or(0);
        let min_y = monitors.iter().map(|m| m.y).min().unwrap_or(0);
        let max_x = monitors
            .iter()
            .map(|m| m.x + m.width as i32)
            .max()
            .unwrap_or(1920);
        let max_y = monitors
            .iter()
            .map(|m| m.y + m.height as i32)
            .max()
            .unwrap_or(1080);
        return Ok(MonitorRect {
            x: min_x,
            y: min_y,
            width: (max_x - min_x).max(1) as u32,
            height: (max_y - min_y).max(1) as u32,
            is_primary: true,
        });
    }

    if let Ok(index) = trimmed.parse::<usize>() {
        if let Some(&m) = monitors.get(index) {
            return Ok(m);
        }
        bail!(
            "monitor index {index} out of range (found {} monitor(s))",
            monitors.len()
        );
    }

    bail!("invalid control.monitor selector '{selector}' (expected 'primary', 'all', or index)")
}

/// Maps mirrored normalized camera coordinates inside an aspect-matched inner box
/// to target monitor pixel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct CoordinateMapper {
    effective_box: [f32; 4],
    mirror_x: bool,
    target: MonitorRect,
}

impl CoordinateMapper {
    pub fn new(
        active_box: [f32; 4],
        mirror_x: bool,
        frame_w: u32,
        frame_h: u32,
        target: MonitorRect,
    ) -> Self {
        let effective_box = fit_aspect_matched_box(
            active_box,
            frame_w.max(1) as f32 / frame_h.max(1) as f32,
            target.width.max(1) as f32 / target.height.max(1) as f32,
        );
        Self {
            effective_box,
            mirror_x,
            target,
        }
    }

    pub fn effective_box(&self) -> [f32; 4] {
        self.effective_box
    }

    pub fn target(&self) -> MonitorRect {
        self.target
    }

    /// Map raw normalized camera coordinates into `[0.0, 1.0]` screen coordinates.
    pub fn map_to_norm(&self, raw_norm: [f32; 2]) -> [f32; 2] {
        let cx = if self.mirror_x {
            1.0 - raw_norm[0]
        } else {
            raw_norm[0]
        };
        let cy = raw_norm[1];

        let [bx1, by1, bx2, by2] = self.effective_box;
        let sx = ((cx - bx1) / (bx2 - bx1).max(1e-4)).clamp(0.0, 1.0);
        let sy = ((cy - by1) / (by2 - by1).max(1e-4)).clamp(0.0, 1.0);
        [sx, sy]
    }

    /// Convert `[0.0, 1.0]` screen coordinates to continuous pixel coordinates on the target monitor.
    pub fn norm_to_screen_px(&self, norm: [f32; 2]) -> [f32; 2] {
        let max_x = (self.target.width.saturating_sub(1)) as f32;
        let max_y = (self.target.height.saturating_sub(1)) as f32;
        let px = self.target.x as f32 + norm[0].clamp(0.0, 1.0) * max_x;
        let py = self.target.y as f32 + norm[1].clamp(0.0, 1.0) * max_y;
        [px, py]
    }
}

/// Shrink the over-long dimension of `active_box` around its midpoint so horizontal and
/// vertical physical hand sensitivity match 1:1 with the target monitor aspect ratio.
pub fn fit_aspect_matched_box(
    active_box: [f32; 4],
    cam_aspect: f32,
    monitor_aspect: f32,
) -> [f32; 4] {
    let [bx1, by1, bx2, by2] = active_box;
    let bw = (bx2 - bx1).max(1e-3);
    let bh = (by2 - by1).max(1e-3);
    let mid_x = 0.5 * (bx1 + bx2);
    let mid_y = 0.5 * (by1 + by2);

    let box_physical_aspect = (bw * cam_aspect) / bh;
    if box_physical_aspect > monitor_aspect {
        let new_bw = (bh * monitor_aspect / cam_aspect).min(bw);
        [mid_x - 0.5 * new_bw, by1, mid_x + 0.5 * new_bw, by2]
    } else if box_physical_aspect < monitor_aspect {
        let new_bh = (bw * cam_aspect / monitor_aspect).min(bh);
        [bx1, mid_y - 0.5 * new_bh, bx2, mid_y + 0.5 * new_bh]
    } else {
        active_box
    }
}
