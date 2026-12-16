use std::path::Path;

use anyhow::{anyhow, Context, Result};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;

const PALM_INPUT_SIZE: usize = 192;
const NUM_ANCHORS: usize = 2016;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PalmDetection {
    pub bbox: [f32; 4],
    pub keypoints: [[f32; 2]; 7],
    pub score: f32,
}

pub struct PalmDetector {
    session: Session,
    input_buf: Vec<f32>,
    anchors: Vec<[f32; 2]>,
    candidates_buf: Vec<PalmDetection>,
    score_threshold: f32,
    nms_threshold: f32,
}

impl PalmDetector {
    pub fn load(
        env: &Environment,
        model_path: &Path,
        intra_threads: usize,
        score_threshold: f32,
        nms_threshold: f32,
    ) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow!("failed to create ORT session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("failed to set ORT optimization level: {e}"))?
            .with_intra_threads(intra_threads)
            .map_err(|e| anyhow!("failed to set ORT intra threads: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("failed to load palm model {}: {e}", model_path.display()))?;

        Ok(Self {
            session,
            input_buf: vec![0.0f32; PALM_INPUT_SIZE * PALM_INPUT_SIZE * 3],
            anchors: generate_anchors(),
            candidates_buf: Vec::with_capacity(32),
            score_threshold,
            nms_threshold,
        })
    }

    pub fn detect(&mut self, rgb: &[u8], width: u32, height: u32) -> Result<Vec<PalmDetection>> {
        let (ratio, pad_left_px, pad_top_px) =
            letterbox_rgb_to_nhwc_f32(rgb, width, height, PALM_INPUT_SIZE, &mut self.input_buf);

        let input_tensor = TensorRef::from_array_view((
            [1usize, PALM_INPUT_SIZE, PALM_INPUT_SIZE, 3],
            self.input_buf.as_slice(),
        ))
        .context("failed to create palm input tensor view")?;

        let outputs = self
            .session
            .run(ort::inputs![input_tensor])
            .context("palm detection inference failed")?;

        let mut reg_idx: Option<usize> = None;
        let mut score_idx: Option<usize> = None;

        for (idx, (_, value)) in outputs.iter().enumerate() {
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .context("failed to extract palm output tensor")?;
            let is_reg = (shape.len() >= 2
                && shape[shape.len() - 2] == NUM_ANCHORS as i64
                && shape[shape.len() - 1] == 18)
                || data.len() == NUM_ANCHORS * 18;
            let is_score = (shape.len() >= 2
                && shape[shape.len() - 2] == NUM_ANCHORS as i64
                && shape[shape.len() - 1] == 1)
                || data.len() == NUM_ANCHORS;
            if is_reg {
                reg_idx = Some(idx);
            } else if is_score {
                score_idx = Some(idx);
            }
        }

        let reg_idx = reg_idx
            .context("palm model did not return expected [1, 2016, 18] regressors tensor")?;
        let score_idx = score_idx
            .context("palm model did not return expected [1, 2016, 1] scores tensor")?;

        let (_, regressors) = outputs[reg_idx]
            .try_extract_tensor::<f32>()
            .context("failed to extract palm regressors tensor")?;
        let (_, scores) = outputs[score_idx]
            .try_extract_tensor::<f32>()
            .context("failed to extract palm scores tensor")?;

        let scale = (width.max(height)) as f32;
        let pad_bias_x = pad_left_px / ratio;
        let pad_bias_y = pad_top_px / ratio;
        let inv_input = 1.0 / PALM_INPUT_SIZE as f32;

        self.candidates_buf.clear();
        for (i, anchor) in self.anchors.iter().enumerate() {
            let prob = sigmoid(scores[i]);
            if prob < self.score_threshold {
                continue;
            }
            let reg = &regressors[i * 18..(i + 1) * 18];
            let cx = (reg[0] * inv_input + anchor[0]) * scale - pad_bias_x;
            let cy = (reg[1] * inv_input + anchor[1]) * scale - pad_bias_y;
            let bw = reg[2] * inv_input * scale;
            let bh = reg[3] * inv_input * scale;

            let bbox = [cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh];
            let mut keypoints = [[0.0f32; 2]; 7];
            for k in 0..7 {
                keypoints[k][0] = (reg[4 + k * 2] * inv_input + anchor[0]) * scale - pad_bias_x;
                keypoints[k][1] = (reg[4 + k * 2 + 1] * inv_input + anchor[1]) * scale - pad_bias_y;
            }

            self.candidates_buf.push(PalmDetection {
                bbox,
                keypoints,
                score: prob,
            });
        }

        Ok(nms_slice(&mut self.candidates_buf, self.nms_threshold))
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Generate the 2,016 SSD anchors used by MediaPipe Palm Detection (192x192).
/// Feature map 24x24 (stride 8, 2 anchors/cell) + 12x12 (stride 16, 6 anchors/cell).
pub fn generate_anchors() -> Vec<[f32; 2]> {
    let mut anchors = Vec::with_capacity(NUM_ANCHORS);

    // Layer 1: 24x24 grid, 2 anchors per cell
    for y in 0..24 {
        let cy = (y as f32 + 0.5) / 24.0;
        for x in 0..24 {
            let cx = (x as f32 + 0.5) / 24.0;
            for _ in 0..2 {
                anchors.push([cx, cy]);
            }
        }
    }

    // Layer 2: 12x12 grid, 6 anchors per cell
    for y in 0..12 {
        let cy = (y as f32 + 0.5) / 12.0;
        for x in 0..12 {
            let cx = (x as f32 + 0.5) / 12.0;
            for _ in 0..6 {
                anchors.push([cx, cy]);
            }
        }
    }

    anchors
}

/// Aspect-preserving resize + black-border letterbox into `dst x dst` NHWC float32 `[0.0, 1.0]`.
/// Returns `(scale_ratio, pad_left_px, pad_top_px)`.
pub fn letterbox_rgb_to_nhwc_f32(
    rgb: &[u8],
    width: u32,
    height: u32,
    dst_size: usize,
    out: &mut [f32],
) -> (f32, f32, f32) {
    assert_eq!(out.len(), dst_size * dst_size * 3);
    out.fill(0.0);

    let w_f = width as f32;
    let h_f = height as f32;
    let dst_f = dst_size as f32;
    let ratio = (dst_f / w_f).min(dst_f / h_f);
    let new_w = ((w_f * ratio) as usize).max(1).min(dst_size);
    let new_h = ((h_f * ratio) as usize).max(1).min(dst_size);

    let pad_left = (dst_size - new_w) / 2;
    let pad_top = (dst_size - new_h) / 2;
    let inv_255 = 1.0 / 255.0;

    for dy in 0..new_h {
        let sy = ((dy as f32 + 0.5) / ratio - 0.5).clamp(0.0, (height - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(height as usize - 1);
        let fy = sy - y0 as f32;
        let out_row = (pad_top + dy) * dst_size * 3;

        for dx in 0..new_w {
            let sx = ((dx as f32 + 0.5) / ratio - 0.5).clamp(0.0, (width - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(width as usize - 1);
            let fx = sx - x0 as f32;

            let i00 = (y0 * width as usize + x0) * 3;
            let i10 = (y0 * width as usize + x1) * 3;
            let i01 = (y1 * width as usize + x0) * 3;
            let i11 = (y1 * width as usize + x1) * 3;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let out_idx = out_row + (pad_left + dx) * 3;
            for c in 0..3 {
                let val = w00 * rgb[i00 + c] as f32
                    + w10 * rgb[i10 + c] as f32
                    + w01 * rgb[i01 + c] as f32
                    + w11 * rgb[i11 + c] as f32;
                out[out_idx + c] = val * inv_255;
            }
        }
    }

    (ratio, pad_left as f32, pad_top as f32)
}

pub fn nms(mut detections: Vec<PalmDetection>, iou_thresh: f32) -> Vec<PalmDetection> {
    nms_slice(&mut detections, iou_thresh)
}

pub fn nms_slice(detections: &mut [PalmDetection], iou_thresh: f32) -> Vec<PalmDetection> {
    detections.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept = Vec::with_capacity(detections.len().min(8));
    for &det in detections.iter() {
        if kept
            .iter()
            .all(|k: &PalmDetection| iou(&det.bbox, &k.bbox) <= iou_thresh)
        {
            kept.push(det);
        }
    }
    kept
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter_w = (x2 - x1).max(0.0);
    let inter_h = (y2 - y1).max(0.0);
    let inter = inter_w * inter_h;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

/// Rank and sort palm detections deterministically using detection confidence,
/// foreground box scale, and proximity to the last tracked palm center.
pub fn rank_palms(
    palms: &[PalmDetection],
    last_center_px: Option<[f32; 2]>,
    frame_diag: f32,
) -> Vec<PalmDetection> {
    let diag = frame_diag.max(1.0);
    let mut scored: Vec<(f32, PalmDetection)> = palms
        .iter()
        .copied()
        .map(|p| {
            let bw = (p.bbox[2] - p.bbox[0]).max(0.0);
            let bh = (p.bbox[3] - p.bbox[1]).max(0.0);
            let size_term = (bw.max(bh) / diag).min(1.0);
            let prox_term = match last_center_px {
                Some([lx, ly]) => {
                    let cx = 0.5 * (p.bbox[0] + p.bbox[2]);
                    let cy = 0.5 * (p.bbox[1] + p.bbox[3]);
                    let dist = ((cx - lx).powi(2) + (cy - ly).powi(2)).sqrt();
                    (1.0 - (dist / diag).min(1.0)).max(0.0)
                }
                None => 0.0,
            };
            let composite = 0.50 * p.score + 0.35 * size_term + 0.15 * prox_term;
            (composite, p)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.into_iter().map(|(_, p)| p).collect()
}

pub fn select_best_palm(
    palms: &[PalmDetection],
    last_center_px: Option<[f32; 2]>,
    frame_diag: f32,
) -> Option<PalmDetection> {
    rank_palms(palms, last_center_px, frame_diag).into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_match_mediapipe_2016_layout() {
        let anchors = generate_anchors();
        assert_eq!(anchors.len(), 2016);
        assert!((anchors[0][0] - 0.02083333).abs() < 1e-5);
        assert!((anchors[0][1] - 0.02083333).abs() < 1e-5);
        let last = anchors.last().unwrap();
        assert!((last[0] - 0.9583333).abs() < 1e-5);
        assert!((last[1] - 0.9583333).abs() < 1e-5);
    }

    #[test]
    fn nms_suppresses_overlapping_lower_score_box() {
        let make = |bbox: [f32; 4], score: f32| PalmDetection {
            bbox,
            keypoints: [[0.0; 2]; 7],
            score,
        };
        let kept = nms(
            vec![
                make([10.0, 10.0, 50.0, 50.0], 0.7),
                make([12.0, 12.0, 52.0, 52.0], 0.9),
                make([200.0, 200.0, 240.0, 240.0], 0.8),
            ],
            0.3,
        );
        assert_eq!(kept.len(), 2);
        assert!((kept[0].score - 0.9).abs() < 1e-6);
        assert!((kept[1].score - 0.8).abs() < 1e-6);
    }

    #[test]
    fn select_best_palm_prefers_foreground_and_proximity() {
        let make = |bbox: [f32; 4], score: f32| PalmDetection {
            bbox,
            keypoints: [[0.0; 2]; 7],
            score,
        };
        let background = make([40.0, 40.0, 80.0, 80.0], 0.85);
        let foreground = make([300.0, 200.0, 460.0, 360.0], 0.82);

        let chosen = select_best_palm(&[background, foreground], None, 800.0).unwrap();
        assert_eq!(chosen.bbox, foreground.bbox);

        // Two equal-sized palms: proximity to last position breaks the tie deterministically
        let left = make([80.0, 200.0, 200.0, 320.0], 0.85);
        let right = make([420.0, 200.0, 540.0, 320.0], 0.85);
        let chosen = select_best_palm(&[left, right], Some([475.0, 255.0]), 800.0).unwrap();
        assert_eq!(chosen.bbox, right.bbox);
    }
}
