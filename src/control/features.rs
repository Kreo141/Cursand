use crate::config::ControlConfig;

/// Configurable pose thresholds for feature extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeatureThresholds {
    pub finger_extended_ratio: f32,
    pub finger_open_resume_ratio: f32,
    pub finger_curled_ratio: f32,
    pub fist_tip_to_palm_ratio: f32,
    pub soft_frame_margin: f32,
}

impl Default for FeatureThresholds {
    fn default() -> Self {
        Self {
            finger_extended_ratio: 1.12,
            finger_open_resume_ratio: 1.08,
            finger_curled_ratio: 0.94,
            fist_tip_to_palm_ratio: 0.85,
            soft_frame_margin: 0.03,
        }
    }
}

impl From<&ControlConfig> for FeatureThresholds {
    fn from(cfg: &ControlConfig) -> Self {
        Self {
            finger_extended_ratio: cfg.finger_extended_ratio,
            finger_open_resume_ratio: cfg.finger_open_resume_ratio,
            finger_curled_ratio: cfg.finger_curled_ratio,
            fist_tip_to_palm_ratio: cfg.fist_tip_to_palm_ratio,
            soft_frame_margin: cfg.soft_frame_margin,
        }
    }
}

/// Scale-invariant and aspect-corrected hand pose features extracted from 21 landmarks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandFeatures {
    /// Raw normalized palm centroid `(L0 + L5 + L9 + L17) / 4` in `[0, 1]` frame coords.
    pub palm_centroid_norm: [f32; 2],
    /// Rigid palm skeleton scale `S = max(|L9 - L0|, |L5 - L17|)` in aspect-corrected coords.
    pub palm_scale: f32,
    /// Normalized distance `|L8 - L4| / S` (index tip to thumb tip).
    pub index_pinch_ratio: f32,
    /// Normalized distance `|L12 - L4| / S` (middle tip to thumb tip).
    pub middle_pinch_ratio: f32,
    /// Wrist-distance extension ratios `|tip - L0| / |pip - L0|` for [index, middle, ring, pinky].
    pub finger_ratios: [f32; 4],
    /// Mean normalized distance from fingertips `[8, 12, 16, 20]` to palm centroid.
    pub mean_tip_to_palm_ratio: f32,
    /// Number of non-thumb fingers with `r_f > finger_extended_ratio`.
    pub extended_count: usize,
    /// Number of non-thumb fingers with `r_f > finger_open_resume_ratio` (used to resume from closed fist).
    pub open_resume_count: usize,
    /// Number of non-thumb fingers with `r_f < finger_curled_ratio`.
    pub curled_count: usize,
    /// True when both ring and pinky fingers are curled (`r_f < finger_curled_ratio`).
    pub ring_pinky_curled: bool,
    /// True when all 4 non-thumb fingers are curled and tips are tucked near palm center.
    pub is_fist_pose: bool,
    /// True when at least 3 non-thumb fingers are extended and the hand is not a fist.
    pub is_open_palm_pose: bool,
    /// True when palm centroid lies inside `[soft_frame_margin, 1.0 - soft_frame_margin]`.
    pub is_in_soft_margin: bool,
}

/// Extract aspect-corrected, scale-invariant hand features using default thresholds.
pub fn extract_features(landmarks_norm: &[[f32; 3]; 21], aspect_ratio: f32) -> HandFeatures {
    extract_features_with_thresholds(landmarks_norm, aspect_ratio, &FeatureThresholds::default())
}

/// Extract aspect-corrected, scale-invariant hand features from 21 normalized MediaPipe landmarks.
pub fn extract_features_with_thresholds(
    landmarks_norm: &[[f32; 3]; 21],
    aspect_ratio: f32,
    thresholds: &FeatureThresholds,
) -> HandFeatures {
    let aspect = aspect_ratio.max(1e-3);
    let ac = |idx: usize| -> [f32; 2] { [landmarks_norm[idx][0] * aspect, landmarks_norm[idx][1]] };

    let l0 = ac(0);
    let l4 = ac(4);
    let l5 = ac(5);
    let l8 = ac(8);
    let l9 = ac(9);
    let l12 = ac(12);
    let l16 = ac(16);
    let l17 = ac(17);
    let l20 = ac(20);

    let palm_centroid_norm = [
        (landmarks_norm[0][0]
            + landmarks_norm[5][0]
            + landmarks_norm[9][0]
            + landmarks_norm[17][0])
            * 0.25,
        (landmarks_norm[0][1]
            + landmarks_norm[5][1]
            + landmarks_norm[9][1]
            + landmarks_norm[17][1])
            * 0.25,
    ];
    let palm_centroid_ac = [palm_centroid_norm[0] * aspect, palm_centroid_norm[1]];

    let palm_scale = dist2(l9, l0).max(dist2(l5, l17)).max(1e-4);
    let index_pinch_ratio = dist2(l8, l4) / palm_scale;
    let middle_pinch_ratio = dist2(l12, l4) / palm_scale;

    let pairs = [(8usize, 6usize), (12, 10), (16, 14), (20, 18)];
    let mut finger_ratios = [0.0f32; 4];
    let mut extended_count = 0usize;
    let mut open_resume_count = 0usize;
    let mut curled_count = 0usize;

    for (i, (tip, pip)) in pairs.into_iter().enumerate() {
        let ratio = dist2(ac(tip), l0) / dist2(ac(pip), l0).max(1e-4);
        finger_ratios[i] = ratio;
        if ratio > thresholds.finger_extended_ratio {
            extended_count += 1;
        }
        if ratio > thresholds.finger_open_resume_ratio {
            open_resume_count += 1;
        }
        if ratio < thresholds.finger_curled_ratio {
            curled_count += 1;
        }
    }

    let mean_tip_to_palm_ratio = (dist2(l8, palm_centroid_ac)
        + dist2(l12, palm_centroid_ac)
        + dist2(l16, palm_centroid_ac)
        + dist2(l20, palm_centroid_ac))
        / (4.0 * palm_scale);

    let ring_pinky_curled = finger_ratios[2] < thresholds.finger_curled_ratio
        && finger_ratios[3] < thresholds.finger_curled_ratio;
    let is_fist_pose =
        curled_count == 4 && mean_tip_to_palm_ratio < thresholds.fist_tip_to_palm_ratio;
    let is_open_palm_pose = extended_count >= 3 && !is_fist_pose;
    let min_m = thresholds.soft_frame_margin;
    let max_m = 1.0 - min_m;
    let is_in_soft_margin = (min_m..=max_m).contains(&palm_centroid_norm[0])
        && (min_m..=max_m).contains(&palm_centroid_norm[1]);

    HandFeatures {
        palm_centroid_norm,
        palm_scale,
        index_pinch_ratio,
        middle_pinch_ratio,
        finger_ratios,
        mean_tip_to_palm_ratio,
        extended_count,
        open_resume_count,
        curled_count,
        ring_pinky_curled,
        is_fist_pose,
        is_open_palm_pose,
        is_in_soft_margin,
    }
}

#[inline]
pub fn dist2(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}
