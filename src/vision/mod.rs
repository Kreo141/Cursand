pub mod landmark_model;
pub mod palm_detector;
pub mod roi;

use anyhow::{anyhow, Result};
use ort::environment::Environment;

use crate::config::ModelsConfig;
use landmark_model::{LandmarkModel, LandmarkResult};
use palm_detector::{rank_palms, PalmDetector};
use roi::HandRoi;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreferredHand {
    Any,
    Right,
    Left,
}

impl PreferredHand {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "right" => Self::Right,
            "left" => Self::Left,
            _ => Self::Any,
        }
    }

    pub fn matches(&self, handedness: f32) -> bool {
        match self {
            Self::Any => true,
            Self::Right => handedness >= 0.5,
            Self::Left => handedness < 0.5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HandObservation {
    pub landmarks_norm: [[f32; 3]; 21],
    pub landmarks_px: [[f32; 3]; 21],
    pub confidence: f32,
    pub handedness: f32,
    pub used_palm_detector: bool,
    pub is_grace_frame: bool,
}

#[derive(Debug, Clone)]
pub struct TrackOutcome {
    pub observation: Option<HandObservation>,
    pub used_palm_detector: bool,
}

pub struct HandTracker {
    _env: Environment,
    palm_detector: PalmDetector,
    landmark_model: LandmarkModel,
    active_roi: Option<HandRoi>,
    low_conf_frames: u32,
    grace_frames: u32,
    conf_threshold: f32,
    preferred_hand: PreferredHand,
    last_good_obs: Option<HandObservation>,
    last_center_px: Option<[f32; 2]>,
}

impl HandTracker {
    pub fn load(cfg: &ModelsConfig, preferred_hand: PreferredHand) -> Result<Self> {
        let env = ort::init()
            .with_name("cursand")
            .build()
            .map_err(|e| anyhow!("failed to initialize ONNX Runtime environment: {e}"))?;

        let palm_detector = PalmDetector::load(
            &env,
            &cfg.palm_model_path,
            cfg.intra_threads,
            cfg.palm_score_threshold,
            cfg.palm_nms_threshold,
        )?;
        let landmark_model =
            LandmarkModel::load(&env, &cfg.landmark_model_path, cfg.intra_threads)?;

        Ok(Self {
            _env: env,
            palm_detector,
            landmark_model,
            active_roi: None,
            low_conf_frames: 0,
            grace_frames: cfg.grace_frames,
            conf_threshold: cfg.landmark_conf_threshold,
            preferred_hand,
            last_good_obs: None,
            last_center_px: None,
        })
    }

    pub fn reset(&mut self) {
        self.active_roi = None;
        self.low_conf_frames = 0;
        self.last_good_obs = None;
    }

    pub fn track(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Option<HandObservation>> {
        Ok(self.track_with_meta(rgb, width, height)?.observation)
    }

    pub fn track_with_meta(
        &mut self,
        rgb: &[u8],
        width: u32,
        height: u32,
    ) -> Result<TrackOutcome> {
        if let Some(roi) = self.active_roi {
            let result = self.landmark_model.infer(rgb, width, height, &roi)?;
            let observation = self.handle_track_result(result, width, height, false);
            return Ok(TrackOutcome {
                observation,
                used_palm_detector: false,
            });
        }

        // Acquire mode: detect candidate palms and rank deterministically.
        let palms = self.palm_detector.detect(rgb, width, height)?;
        if palms.is_empty() {
            return Ok(TrackOutcome {
                observation: None,
                used_palm_detector: true,
            });
        }

        let diag = ((width * width + height * height) as f32).sqrt();
        let ranked = rank_palms(&palms, self.last_center_px, diag);

        // Evaluate top candidate (and check 2nd candidate if preferred_hand does not match).
        let max_checks = if self.preferred_hand == PreferredHand::Any {
            1
        } else {
            ranked.len().min(2)
        };

        let mut fallback: Option<(LandmarkResult, HandRoi)> = None;
        for palm in ranked.into_iter().take(max_checks) {
            let roi = HandRoi::from_palm(palm.bbox, &palm.keypoints);
            let result = self.landmark_model.infer(rgb, width, height, &roi)?;
            if result.confidence >= self.conf_threshold {
                if self.preferred_hand.matches(result.handedness) {
                    self.active_roi = Some(roi);
                    let observation = self.handle_track_result(result, width, height, true);
                    return Ok(TrackOutcome {
                        observation,
                        used_palm_detector: true,
                    });
                }
                if fallback.is_none() {
                    fallback = Some((result, roi));
                }
            }
        }

        if let Some((result, roi)) = fallback {
            let _ = (result, roi);
        }
        Ok(TrackOutcome {
            observation: None,
            used_palm_detector: true,
        })
    }

    fn handle_track_result(
        &mut self,
        result: LandmarkResult,
        width: u32,
        height: u32,
        used_palm_detector: bool,
    ) -> Option<HandObservation> {
        if result.confidence >= self.conf_threshold {
            self.low_conf_frames = 0;
            self.active_roi = Some(HandRoi::from_landmarks(&result.landmarks_px));

            let inv_w = 1.0 / width.max(1) as f32;
            let inv_h = 1.0 / height.max(1) as f32;
            let mut landmarks_norm = [[0.0f32; 3]; 21];
            for i in 0..21 {
                landmarks_norm[i] = [
                    result.landmarks_px[i][0] * inv_w,
                    result.landmarks_px[i][1] * inv_h,
                    result.landmarks_px[i][2] * inv_w,
                ];
            }

            let cx = (result.landmarks_px[0][0]
                + result.landmarks_px[5][0]
                + result.landmarks_px[9][0]
                + result.landmarks_px[17][0])
                * 0.25;
            let cy = (result.landmarks_px[0][1]
                + result.landmarks_px[5][1]
                + result.landmarks_px[9][1]
                + result.landmarks_px[17][1])
                * 0.25;
            self.last_center_px = Some([cx, cy]);

            let obs = HandObservation {
                landmarks_norm,
                landmarks_px: result.landmarks_px,
                confidence: result.confidence,
                handedness: result.handedness,
                used_palm_detector,
                is_grace_frame: false,
            };
            self.last_good_obs = Some(obs.clone());
            return Some(obs);
        }

        if !used_palm_detector {
            if let Some(mut grace_obs) = apply_grace_window(
                &mut self.low_conf_frames,
                self.grace_frames,
                &self.last_good_obs,
            ) {
                grace_obs.used_palm_detector = false;
                return Some(grace_obs);
            }
        }

        self.active_roi = None;
        self.low_conf_frames = 0;
        self.last_good_obs = None;
        None
    }
}

/// Hold the last good observation for up to `grace_frames` low-confidence frames
/// so single-frame blur or dim-light flicker does not drop an active drag.
pub fn apply_grace_window(
    low_conf_frames: &mut u32,
    grace_frames: u32,
    last_good_obs: &Option<HandObservation>,
) -> Option<HandObservation> {
    if *low_conf_frames < grace_frames {
        *low_conf_frames += 1;
        if let Some(obs) = last_good_obs {
            let mut held = obs.clone();
            held.is_grace_frame = true;
            return Some(held);
        }
    }
    None
}

/// Estimate mean Rec.601 luma (`0..255`) by striding every 16th RGB pixel.
pub fn estimate_mean_luma(rgb: &[u8]) -> f32 {
    if rgb.len() < 3 {
        return 0.0;
    }
    let step = 16usize;
    let mut sum = 0.0f64;
    let mut count = 0u64;
    for chunk in rgb.chunks_exact(3).step_by(step) {
        let r = chunk[0] as f64;
        let g = chunk[1] as f64;
        let b = chunk[2] as f64;
        sum += 0.299 * r + 0.587 * g + 0.114 * b;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grace_window_holds_last_observation_before_dropping() {
        let obs = Some(HandObservation {
            landmarks_norm: [[0.5; 3]; 21],
            landmarks_px: [[320.0, 240.0, 0.0]; 21],
            confidence: 0.9,
            handedness: 0.9,
            used_palm_detector: false,
            is_grace_frame: false,
        });
        let mut low_count = 0u32;

        let g1 = apply_grace_window(&mut low_count, 2, &obs).unwrap();
        assert!(g1.is_grace_frame);
        let g2 = apply_grace_window(&mut low_count, 2, &obs).unwrap();
        assert!(g2.is_grace_frame);

        assert!(apply_grace_window(&mut low_count, 2, &obs).is_none());
    }

    #[test]
    fn luma_estimate_distinguishes_dark_and_bright_frames() {
        let dark = vec![15u8; 640 * 480 * 3];
        let bright = vec![200u8; 640 * 480 * 3];
        assert!(estimate_mean_luma(&dark) < 20.0);
        assert!(estimate_mean_luma(&bright) > 195.0);
    }

    #[test]
    fn preferred_hand_matches_correctly() {
        assert!(PreferredHand::Any.matches(0.1));
        assert!(PreferredHand::Any.matches(0.9));
        assert!(PreferredHand::Right.matches(0.8));
        assert!(!PreferredHand::Right.matches(0.2));
        assert!(PreferredHand::Left.matches(0.2));
        assert!(!PreferredHand::Left.matches(0.8));
    }
}
