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
        // Match by name if available and fall back to shape/order defensively.
        let mut screen_landmarks: Option<Vec<f32>> = None;
        let mut scalars: Vec<(&str, f32)> = Vec::new();

        for (name, value) in outputs.iter() {
            let (_shape, data) = value
                .try_extract_tensor::<f32>()
                .context("failed to extract landmark output tensor")?;
            if data.len() == 63 {
                if name.to_ascii_lowercase().contains("world") {
                    continue;
                }
                if screen_landmarks.is_none() {
                    screen_landmarks = Some(data.to_vec());
                }
            } else if data.len() == 1 {
                scalars.push((name, data[0]));
            }
        }

        let raw_lm = screen_landmarks
            .context("landmark model did not return expected [1, 63] landmarks tensor")?;

        let mut confidence = None;
        let mut handedness = None;
        for &(name, val) in &scalars {
            let lower = name.to_ascii_lowercase();
            if lower.contains("handflag") || lower.contains("score") || lower.contains("conf") {
                confidence = Some(val);
            } else if lower.contains("handed") {
                handedness = Some(val);
            }
        }
        let confidence = confidence
            .or_else(|| scalars.first().map(|s| s.1))
            .context("landmark model did not return confidence score")?;
        let handedness = handedness
            .or_else(|| scalars.get(1).map(|s| s.1))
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
