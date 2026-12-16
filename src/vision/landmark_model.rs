use std::path::Path;

use anyhow::{anyhow, Context, Result};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;

use super::roi::{crop_rotated_rgb_to_nhwc_f32, project_crop_point_to_image, HandRoi};

const LANDMARK_INPUT_SIZE: usize = 224;

#[derive(Debug, Clone, Copy)]
pub struct LandmarkResult {
    pub landmarks_px: [[f32; 3]; 21],
    pub confidence: f32,
    pub handedness: f32,
}

pub struct LandmarkModel {
    session: Session,
    input_buf: Vec<f32>,
}

impl LandmarkModel {
    pub fn load(env: &Environment, model_path: &Path, intra_threads: usize) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow!("failed to create ORT session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("failed to set ORT optimization level: {e}"))?
            .with_intra_threads(intra_threads)
            .map_err(|e| anyhow!("failed to set ORT intra threads: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| {
                anyhow!("failed to load landmark model {}: {e}", model_path.display())
            })?;

        Ok(Self {
            session,
            input_buf: vec![0.0f32; LANDMARK_INPUT_SIZE * LANDMARK_INPUT_SIZE * 3],
        })
    }

    pub fn infer(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
        roi: &HandRoi,
    ) -> Result<LandmarkResult> {
        crop_rotated_rgb_to_nhwc_f32(
            rgb,
            width,
            height,
            roi,
            LANDMARK_INPUT_SIZE,
            &mut self.input_buf,
        );

        let input_tensor = TensorRef::from_array_view((
            [1usize, LANDMARK_INPUT_SIZE, LANDMARK_INPUT_SIZE, 3],
            self.input_buf.as_slice(),
        ))
        .context("failed to create landmark input tensor view")?;

        let outputs = self
            .session
            .run(ort::inputs![input_tensor])
            .context("hand landmark inference failed")?;

        // OpenCV Zoo handpose outputs in order:
        // [0] screen landmarks (1, 63), [1] conf (1, 1), [2] handedness (1, 1), [3] world landmarks (1, 63).
        // Borrow slices directly and use stack arrays to avoid per-frame heap allocations.
        let mut lm_idx: Option<usize> = None;
        let mut scalars: [(&str, f32); 4] = [("", 0.0); 4];
        let mut scalar_count = 0usize;

        for (idx, (name, value)) in outputs.iter().enumerate() {
            let (_shape, data) = value
                .try_extract_tensor::<f32>()
                .context("failed to extract landmark output tensor")?;
            if data.len() == 63 {
                if contains_ascii_ci(name, "world") {
                    continue;
                }
                if lm_idx.is_none() {
                    lm_idx = Some(idx);
                }
            } else if data.len() == 1 && scalar_count < scalars.len() {
                scalars[scalar_count] = (name, data[0]);
                scalar_count += 1;
            }
        }

        let lm_idx = lm_idx
            .context("landmark model did not return expected [1, 63] landmarks tensor")?;
        let (_, raw_lm) = outputs[lm_idx]
            .try_extract_tensor::<f32>()
            .context("failed to extract landmark coordinates tensor")?;

        let mut confidence = None;
        let mut handedness = None;
        for &(name, val) in &scalars[..scalar_count] {
            if contains_ascii_ci(name, "handflag")
                || contains_ascii_ci(name, "score")
                || contains_ascii_ci(name, "conf")
            {
                confidence = Some(val);
            } else if contains_ascii_ci(name, "handed") {
                handedness = Some(val);
            }
        }
        let confidence = confidence
            .or_else(|| (scalar_count > 0).then_some(scalars[0].1))
            .context("landmark model did not return confidence score")?;
        let handedness = handedness
            .or_else(|| (scalar_count > 1).then_some(scalars[1].1))
            .unwrap_or(0.5);

        let mut landmarks_px = [[0.0f32; 3]; 21];
        for i in 0..21 {
            let lx = raw_lm[i * 3];
            let ly = raw_lm[i * 3 + 1];
            let lz = raw_lm[i * 3 + 2];
            landmarks_px[i] =
                project_crop_point_to_image(roi, LANDMARK_INPUT_SIZE as f32, lx, ly, lz);
        }

        Ok(LandmarkResult {
            landmarks_px,
            confidence,
            handedness,
        })
    }
}

#[inline]
fn contains_ascii_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return n.is_empty();
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}
