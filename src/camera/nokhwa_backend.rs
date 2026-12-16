use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType};
use nokhwa::Camera;

use super::{CameraSource, Frame};
use crate::config::CameraConfig;

pub struct NokhwaCamera {
    camera: Camera,
    width: u32,
    height: u32,
}

impl NokhwaCamera {
    pub fn open(cfg: &CameraConfig) -> Result<Self> {
        let index = CameraIndex::Index(cfg.index);
        let requested = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(
            CameraFormat::new_from(cfg.width, cfg.height, FrameFormat::MJPEG, cfg.fps),
        ));
        let mut camera =
            Camera::new(index, requested).context("failed to initialize nokhwa camera")?;
        camera
            .open_stream()
            .context("failed to start camera stream")?;
        let res = camera.resolution();
        Ok(Self {
            camera,
            width: res.width(),
            height: res.height(),
        })
    }
}

impl CameraSource for NokhwaCamera {
    fn next_frame(&mut self, _timeout: Duration) -> Result<Option<Frame>> {
        let buffer = self.camera.frame().context("failed to read camera frame")?;
        let decoded = buffer
            .decode_image::<RgbFormat>()
            .context("failed to decode frame to RGB24")?;
        let captured_at = Instant::now();
        Ok(Some(Frame {
            width: decoded.width(),
            height: decoded.height(),
            rgb: decoded.into_raw(),
            captured_at,
        }))
    }

    fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}
