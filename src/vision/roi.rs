/// Oriented square region of interest in source image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandRoi {
    pub cx: f32,
    pub cy: f32,
    pub box_size: f32,
    /// Unit vector pointing from wrist toward middle knuckle (upright "up" in crop space).
    pub up: [f32; 2],
}

impl HandRoi {
    /// Unit vector pointing right in crop space (90 degrees clockwise from `up` in image coords).
    #[inline]
    pub fn right(&self) -> [f32; 2] {
        [-self.up[1], self.up[0]]
    }

    /// Build an initial hand ROI from a palm detection bbox and 7 palm keypoints.
    pub fn from_palm(bbox_xyxy: [f32; 4], kpts: &[[f32; 2]; 7]) -> Self {
        // Keypoint 0 = wrist base, Keypoint 2 = middle finger MCP.
        let up = normalize_or_default([kpts[2][0] - kpts[0][0], kpts[2][1] - kpts[0][1]]);
        let right = [-up[1], up[0]];
        let down = [-up[0], -up[1]];

        let mut u_min = f32::INFINITY;
        let mut u_max = f32::NEG_INFINITY;
        let mut v_min = f32::INFINITY;
        let mut v_max = f32::NEG_INFINITY;

        for &[px, py] in kpts {
            let u = px * right[0] + py * right[1];
            let v = px * down[0] + py * down[1];
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }

        let u_center = 0.5 * (u_min + u_max);
        let h_rot = (v_max - v_min).max(1.0);
        // Shift toward fingers (-0.4 * h_rot along `down` == +0.4 * h_rot along `up`).
        let v_center = 0.5 * (v_min + v_max) - 0.4 * h_rot;

        let cx = u_center * right[0] + v_center * down[0];
        let cy = u_center * right[1] + v_center * down[1];

        let bbox_w = (bbox_xyxy[2] - bbox_xyxy[0]).abs();
        let bbox_h = (bbox_xyxy[3] - bbox_xyxy[1]).abs();
        let kpt_span = (u_max - u_min).max(h_rot);
        let box_size = (3.0 * kpt_span).max(2.4 * bbox_w.max(bbox_h)).max(32.0);

        Self {
            cx,
            cy,
            box_size,
            up,
        }
    }

    /// Build the next frame's ROI from the 21 tracked landmarks in source pixel coordinates.
    pub fn from_landmarks(landmarks_px: &[[f32; 3]; 21]) -> Self {
        let up = normalize_or_default([
            landmarks_px[9][0] - landmarks_px[0][0],
            landmarks_px[9][1] - landmarks_px[0][1],
        ]);
        let right = [-up[1], up[0]];
        let down = [-up[0], -up[1]];

        let mut u_min = f32::INFINITY;
        let mut u_max = f32::NEG_INFINITY;
        let mut v_min = f32::INFINITY;
        let mut v_max = f32::NEG_INFINITY;

        for &[px, py, _] in landmarks_px {
            let u = px * right[0] + py * right[1];
            let v = px * down[0] + py * down[1];
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }

        let u_center = 0.5 * (u_min + u_max);
        let h_rot = (v_max - v_min).max(1.0);
        let v_center = 0.5 * (v_min + v_max) - 0.1 * h_rot;

        let cx = u_center * right[0] + v_center * down[0];
        let cy = u_center * right[1] + v_center * down[1];
        let box_size = (1.65 * (u_max - u_min).max(h_rot)).max(32.0);

        Self {
            cx,
            cy,
            box_size,
            up,
        }
    }
}

#[inline]
fn normalize_or_default(v: [f32; 2]) -> [f32; 2] {
    let len = (v[0] * v[0] + v[1] * v[1]).sqrt();
    if len > 1e-5 {
        [v[0] / len, v[1] / len]
    } else {
        [0.0, -1.0]
    }
}

/// Sample an upright `dst_size x dst_size` RGB crop (NHWC float32 in `[0.0, 1.0]`)
/// directly from an RGB24 frame using bilinear interpolation.
pub fn crop_rotated_rgb_to_nhwc_f32(
    rgb: &[u8],
    width: u32,
    height: u32,
    roi: &HandRoi,
    dst_size: usize,
    out: &mut [f32],
) {
    assert_eq!(out.len(), dst_size * dst_size * 3);
    let w = width as i32;
    let h = height as i32;
    let r = roi.right();
    let up = roi.up;
    let inv_dst = 1.0 / dst_size as f32;
    let inv_255 = 1.0 / 255.0;

    for row in 0..dst_size {
        let v = (row as f32 + 0.5) * inv_dst - 0.5;
        let base_x = roi.cx - v * up[0] * roi.box_size;
        let base_y = roi.cy - v * up[1] * roi.box_size;
        let row_offset = row * dst_size * 3;

        for col in 0..dst_size {
            let u = (col as f32 + 0.5) * inv_dst - 0.5;
            let sx = base_x + u * r[0] * roi.box_size - 0.5;
            let sy = base_y + u * r[1] * roi.box_size - 0.5;

            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let idx = row_offset + col * 3;
            if x0 < -1 || y0 < -1 || x0 >= w || y0 >= h {
                out[idx] = 0.0;
                out[idx + 1] = 0.0;
                out[idx + 2] = 0.0;
                continue;
            }

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let p00 = sample_rgb_zero_pad(rgb, w, h, x0, y0);
            let p10 = sample_rgb_zero_pad(rgb, w, h, x0 + 1, y0);
            let p01 = sample_rgb_zero_pad(rgb, w, h, x0, y0 + 1);
            let p11 = sample_rgb_zero_pad(rgb, w, h, x0 + 1, y0 + 1);

            for c in 0..3 {
                let val = w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
                out[idx + c] = val * inv_255;
            }
        }
    }
}

#[inline]
fn sample_rgb_zero_pad(rgb: &[u8], w: i32, h: i32, x: i32, y: i32) -> [f32; 3] {
    if x < 0 || y < 0 || x >= w || y >= h {
        [0.0, 0.0, 0.0]
    } else {
        let base = ((y as usize) * (w as usize) + (x as usize)) * 3;
        [rgb[base] as f32, rgb[base + 1] as f32, rgb[base + 2] as f32]
    }
}

/// Project a landmark `(lx, ly, lz)` from `crop_size x crop_size` crop pixels
/// back into source image pixel coordinates.
#[inline]
pub fn project_crop_point_to_image(
    roi: &HandRoi,
    crop_size: f32,
    lx: f32,
    ly: f32,
    lz: f32,
) -> [f32; 3] {
    let r = roi.right();
    let up = roi.up;
    let u = lx / crop_size - 0.5;
    let v = ly / crop_size - 0.5;
    let scale = roi.box_size / crop_size;

    let img_x = roi.cx + (u * r[0] - v * up[0]) * roi.box_size;
    let img_y = roi.cy + (u * r[1] - v * up[1]) * roi.box_size;
    let img_z = lz * scale;
    [img_x, img_y, img_z]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_and_back_project_round_trips_across_rotations() {
        let angles_deg = [0.0f32, 45.0, 90.0, -135.0];
        let crop_size = 224.0f32;

        for deg in angles_deg {
            let rad = deg.to_radians();
            let roi = HandRoi {
                cx: 310.0,
                cy: 225.0,
                box_size: 180.0,
                up: [rad.sin(), -rad.cos()],
            };
            let r = roi.right();

            // Sample point inside crop in (lx, ly)
            let lx = 73.5f32;
            let ly = 148.25f32;
            let lz = -12.0f32;

            let projected = project_crop_point_to_image(&roi, crop_size, lx, ly, lz);

            // Recompute crop coordinates directly from projected image point
            let dx = projected[0] - roi.cx;
            let dy = projected[1] - roi.cy;
            let u = (dx * r[0] + dy * r[1]) / roi.box_size;
            let v = -(dx * roi.up[0] + dy * roi.up[1]) / roi.box_size;

            let recovered_lx = (u + 0.5) * crop_size;
            let recovered_ly = (v + 0.5) * crop_size;

            assert!((recovered_lx - lx).abs() < 1e-4, "deg={deg}");
            assert!((recovered_ly - ly).abs() < 1e-4, "deg={deg}");
        }
    }

    #[test]
    fn crop_samples_known_pixel_correctly() {
        // 100x100 black image with one white pixel at (60, 40)
        let w = 100u32;
        let h = 100u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        let idx = (40 * w as usize + 60) * 3;
        rgb[idx] = 255;
        rgb[idx + 1] = 255;
        rgb[idx + 2] = 255;

        let roi = HandRoi {
            cx: 60.5,
            cy: 40.5,
            box_size: 20.0,
            up: [0.0, -1.0],
        };
        let dst = 20usize;
        let mut out = vec![0.0f32; dst * dst * 3];
        crop_rotated_rgb_to_nhwc_f32(&rgb, w, h, &roi, dst, &mut out);

        // Center pixel of 20x20 crop should see the white pixel
        let c = (10 * dst + 10) * 3;
        assert!(out[c] > 0.2);
    }
}
