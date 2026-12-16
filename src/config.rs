use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Parser;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Parser)]
#[command(
    name = "cursand",
    version,
    about = "Lightweight real-time camera-based hand cursor controller"
)]
pub struct CliArgs {
    /// Camera device index (e.g., 0 for /dev/video0)
    #[arg(long)]
    pub camera: Option<u32>,

    /// Path to TOML configuration file
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Enable visual debug overlay (planned in Phase 3)
    #[arg(long)]
    pub debug: bool,

    /// Print rolling FPS and latency statistics every 2 seconds
    #[arg(long)]
    pub stats: bool,

    /// Log pointer actions without moving or clicking the OS mouse
    #[arg(long)]
    pub dry_run: bool,

    /// Stop automatically after processing N frames (useful for smoke tests)
    #[arg(long)]
    pub max_frames: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AppConfig {
    pub camera: CameraConfig,
    pub models: ModelsConfig,
    pub control: ControlConfig,
    pub hotkeys: HotkeysConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CameraConfig {
    pub index: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub mirror_x: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ModelsConfig {
    pub palm_model_path: PathBuf,
    pub landmark_model_path: PathBuf,
    pub intra_threads: usize,
    pub palm_score_threshold: f32,
    pub palm_nms_threshold: f32,
    pub landmark_conf_threshold: f32,
    pub grace_frames: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ControlConfig {
    pub active_box: [f32; 4],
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
    pub finger_extended_ratio: f32,
    pub finger_open_resume_ratio: f32,
    pub finger_curled_ratio: f32,
    pub fist_tip_to_palm_ratio: f32,
    pub soft_frame_margin: f32,
    pub one_euro_min_cutoff: f32,
    pub one_euro_beta: f32,
    pub one_euro_d_cutoff: f32,
    pub deadzone_px: f32,
    pub monitor: String,
    pub preferred_hand: String,
    pub drag_breakaway_px: f32,
    pub drag_hold_breakaway_px: f32,
    pub drag_hold_ms: u64,
    pub low_light_luma_threshold: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HotkeysConfig {
    pub pause: String,
    pub quit: String,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            camera: CameraConfig::default(),
            models: ModelsConfig::default(),
            control: ControlConfig::default(),
            hotkeys: HotkeysConfig::default(),
        }
    }
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            index: 0,
            width: 640,
            height: 480,
            fps: 30,
            mirror_x: true,
        }
    }
}

impl Default for ModelsConfig {
    fn default() -> Self {
        Self {
            palm_model_path: PathBuf::from("models/palm_detection_mediapipe_2023feb.onnx"),
            landmark_model_path: PathBuf::from("models/handpose_estimation_mediapipe_2023feb.onnx"),
            intra_threads: 2,
            palm_score_threshold: 0.5,
            palm_nms_threshold: 0.3,
            landmark_conf_threshold: 0.5,
            grace_frames: 2,
        }
    }
}

impl Default for ControlConfig {
    fn default() -> Self {
        Self {
            active_box: [0.18, 0.15, 0.82, 0.78],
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
            finger_extended_ratio: 1.12,
            finger_open_resume_ratio: 1.08,
            finger_curled_ratio: 0.94,
            fist_tip_to_palm_ratio: 0.85,
            soft_frame_margin: 0.03,
            one_euro_min_cutoff: 1.2,
            one_euro_beta: 2.5,
            one_euro_d_cutoff: 1.0,
            deadzone_px: 1.5,
            monitor: "primary".to_string(),
            preferred_hand: "any".to_string(),
            drag_breakaway_px: 12.0,
            drag_hold_breakaway_px: 6.0,
            drag_hold_ms: 180,
            low_light_luma_threshold: 45.0,
        }
    }
}

impl Default for HotkeysConfig {
    fn default() -> Self {
        Self {
            pause: "Ctrl+Alt+P".to_string(),
            quit: "Ctrl+Alt+Q".to_string(),
        }
    }
}

impl AppConfig {
    /// Load configuration from an explicit path, `./config.default.toml` if present, or defaults.
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let cfg = match path {
            Some(p) => {
                let raw = fs::read_to_string(p)
                    .with_context(|| format!("failed to read config file {}", p.display()))?;
                toml::from_str::<Self>(&raw)
                    .with_context(|| format!("failed to parse TOML in {}", p.display()))?
            }
            None => {
                let default_path = Path::new("config.default.toml");
                if default_path.exists() {
                    let raw = fs::read_to_string(default_path).with_context(|| {
                        format!("failed to read {}", default_path.display())
                    })?;
                    toml::from_str::<Self>(&raw).with_context(|| {
                        format!("failed to parse TOML in {}", default_path.display())
                    })?
                } else {
                    Self::default()
                }
            }
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Apply CLI overrides on top of loaded configuration and re-validate.
    pub fn apply_cli(&mut self, cli: &CliArgs) -> Result<()> {
        if let Some(cam) = cli.camera {
            self.camera.index = cam;
        }
        self.validate()
    }

    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.camera.width == 0 || self.camera.height == 0 {
            bail!("camera dimensions must be > 0");
        }
        if self.camera.fps == 0 {
            bail!("camera fps must be > 0");
        }
        if self.models.intra_threads == 0 {
            bail!("models.intra_threads must be >= 1");
        }
        if !(0.0..=1.0).contains(&self.models.palm_score_threshold)
            || !(0.0..=1.0).contains(&self.models.palm_nms_threshold)
            || !(0.0..=1.0).contains(&self.models.landmark_conf_threshold)
        {
            bail!("model thresholds must be in [0.0, 1.0]");
        }
        let [x1, y1, x2, y2] = self.control.active_box;
        if !(0.0 <= x1 && x1 < x2 && x2 <= 1.0 && 0.0 <= y1 && y1 < y2 && y2 <= 1.0) {
            bail!("control.active_box must satisfy 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0");
        }
        if self.control.pinch_enter_ratio <= 0.0
            || self.control.pinch_enter_ratio >= self.control.pinch_exit_ratio
        {
            bail!("control.pinch_enter_ratio must be > 0 and < pinch_exit_ratio");
        }
        if self.control.one_euro_min_cutoff <= 0.0
            || self.control.one_euro_d_cutoff <= 0.0
            || self.control.one_euro_beta < 0.0
        {
            bail!("One Euro filter parameters must be positive (beta >= 0)");
        }
        if self.control.deadzone_px < 0.0 {
            bail!("control.deadzone_px must be >= 0");
        }
        let hand = self.control.preferred_hand.to_ascii_lowercase();
        if hand != "any" && hand != "right" && hand != "left" {
            bail!("control.preferred_hand must be one of: any, right, left");
        }
        if self.control.drag_hold_breakaway_px < 0.0
            || self.control.drag_breakaway_px < self.control.drag_hold_breakaway_px
        {
            bail!("control.drag_breakaway_px must be >= drag_hold_breakaway_px >= 0");
        }
        if self.control.pinch_disambiguation_margin < 0.0 {
            bail!("control.pinch_disambiguation_margin must be >= 0");
        }
        if self.control.pinch_approach_ratio < self.control.pinch_enter_ratio {
            bail!("control.pinch_approach_ratio must be >= pinch_enter_ratio");
        }
        if self.control.pinch_approach_freeze_px < 0.0 {
            bail!("control.pinch_approach_freeze_px must be >= 0");
        }
        if self.control.finger_curled_ratio <= 0.0
            || self.control.finger_curled_ratio >= self.control.finger_open_resume_ratio
            || self.control.finger_open_resume_ratio > self.control.finger_extended_ratio
        {
            bail!("finger ratios must satisfy 0 < finger_curled_ratio < finger_open_resume_ratio <= finger_extended_ratio");
        }
        if self.control.fist_tip_to_palm_ratio <= 0.0 {
            bail!("control.fist_tip_to_palm_ratio must be > 0");
        }
        if !(0.0..0.45).contains(&self.control.soft_frame_margin) {
            bail!("control.soft_frame_margin must be in [0.0, 0.45)");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_toml_matches_struct_defaults() {
        let raw = include_str!("../config.default.toml");
        let parsed: AppConfig = toml::from_str(raw).expect("default TOML must parse");
        assert_eq!(parsed, AppConfig::default());
        parsed.validate().expect("default config must validate");
    }

    #[test]
    fn cli_overrides_camera_index() {
        let mut cfg = AppConfig::default();
        let cli = CliArgs::parse_from(["cursand", "--camera", "2", "--dry-run", "--stats"]);
        cfg.apply_cli(&cli).unwrap();
        assert_eq!(cfg.camera.index, 2);
        assert!(cli.dry_run);
        assert!(cli.stats);
    }

    #[test]
    fn invalid_configs_fail_validation() {
        let mut cfg = AppConfig::default();
        cfg.camera.width = 0;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.models.intra_threads = 0;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.control.active_box = [0.8, 0.1, 0.2, 0.9];
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.control.pinch_enter_ratio = 0.45;
        cfg.control.pinch_exit_ratio = 0.35;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.control.pinch_approach_ratio = 0.20;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.control.finger_curled_ratio = 1.15;
        assert!(cfg.validate().is_err());

        let mut cfg = AppConfig::default();
        cfg.control.soft_frame_margin = 0.5;
        assert!(cfg.validate().is_err());
    }
}
