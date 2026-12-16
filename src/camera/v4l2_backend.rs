use std::ptr::NonNull;
use std::slice;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use jpeg_decoder::Decoder;

use super::{CameraSource, Frame};
use crate::config::CameraConfig;

#[repr(C)]
struct V4l2CamHandle {
    _private: [u8; 0],
}

extern "C" {
    fn v4l2_cam_open(
        index: u32,
        req_width: u32,
        req_height: u32,
        req_fps: u32,
        out_width: *mut u32,
        out_height: *mut u32,
        out_fourcc: *mut u32,
    ) -> *mut V4l2CamHandle;

    fn v4l2_cam_grab(
        cam: *mut V4l2CamHandle,
        timeout_ms: libc::c_int,
        out_ptr: *mut *const u8,
        out_len: *mut usize,
        out_index: *mut u32,
    ) -> libc::c_int;

    fn v4l2_cam_release_frame(cam: *mut V4l2CamHandle, index: u32) -> libc::c_int;

    fn v4l2_cam_close(cam: *mut V4l2CamHandle);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PixelFormat {
    Mjpeg,
    Yuyv,
}

pub struct V4l2Camera {
    handle: NonNull<V4l2CamHandle>,
    width: u32,
    height: u32,
    format: PixelFormat,
}

// V4l2CamHandle is owned exclusively by V4l2Camera and never shared across threads.
unsafe impl Send for V4l2Camera {}

struct BufferReleaseGuard<'a> {
    handle: *mut V4l2CamHandle,
    index: u32,
    _marker: std::marker::PhantomData<&'a mut V4l2Camera>,
}

impl Drop for BufferReleaseGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = v4l2_cam_release_frame(self.handle, self.index);
        }
    }
}

impl V4l2Camera {
    pub fn open(cfg: &CameraConfig) -> Result<Self> {
        let mut width = 0u32;
        let mut height = 0u32;
        let mut fourcc_tag = 0u32;

        let ptr = unsafe {
            v4l2_cam_open(
                cfg.index,
                cfg.width,
                cfg.height,
                cfg.fps,
                &mut width,
                &mut height,
                &mut fourcc_tag,
            )
        };

        let Some(handle) = NonNull::new(ptr) else {
            bail!(
                "failed to open /dev/video{} in MJPEG or YUYV mode ({}x{} @ {} fps)",
                cfg.index,
                cfg.width,
                cfg.height,
                cfg.fps
            );
        };

        let format = match fourcc_tag {
            1 => PixelFormat::Mjpeg,
            2 => PixelFormat::Yuyv,
            other => {
                unsafe { v4l2_cam_close(handle.as_ptr()) };
                bail!("unsupported V4L2 format tag {other}");
            }
        };

        tracing::info!(
            device = cfg.index,
            width,
            height,
            ?format,
            "opened Linux V4L2 camera"
        );

        Ok(Self {
            handle,
            width,
            height,
            format,
        })
    }
}

impl Drop for V4l2Camera {
    fn drop(&mut self) {
        unsafe {
            v4l2_cam_close(self.handle.as_ptr());
        }
    }
}

impl CameraSource for V4l2Camera {
    fn next_frame(&mut self, timeout: Duration) -> Result<Option<Frame>> {
        self.next_frame_into(timeout, None)
    }

    fn next_frame_into(
        &mut self,
        timeout: Duration,
        reuse_buf: Option<Vec<u8>>,
    ) -> Result<Option<Frame>> {
        let timeout_ms = timeout.as_millis().min(i32::MAX as u128) as libc::c_int;
        let mut ptr: *const u8 = std::ptr::null();
        let mut len: usize = 0;
        let mut idx: u32 = 0;

        let status = unsafe {
            v4l2_cam_grab(
                self.handle.as_ptr(),
                timeout_ms,
                &mut ptr,
                &mut len,
                &mut idx,
            )
        };

        if status == 0 {
            return Ok(None);
        }
        if status < 0 || ptr.is_null() {
            bail!("V4L2 frame grab failed (status={status})");
        }

        let captured_at = Instant::now();
        let _guard = BufferReleaseGuard {
            handle: self.handle.as_ptr(),
            index: idx,
            _marker: std::marker::PhantomData,
        };

        let raw = unsafe { slice::from_raw_parts(ptr, len) };
        let rgb = match self.format {
            PixelFormat::Mjpeg => decode_mjpeg_to_rgb(raw, self.width, self.height)?,
            PixelFormat::Yuyv => decode_yuyv_to_rgb(raw, self.width, self.height, reuse_buf)?,
        };

        Ok(Some(Frame {
            width: self.width,
            height: self.height,
            rgb,
            captured_at,
        }))
    }

    fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

fn decode_mjpeg_to_rgb(data: &[u8], expected_w: u32, expected_h: u32) -> Result<Vec<u8>> {
    let mut decoder = Decoder::new(data);
    let pixels = decoder.decode().context("failed to decode MJPEG frame")?;
    let info = decoder.info().context("missing JPEG frame info")?;
    if info.width as u32 != expected_w || info.height as u32 != expected_h {
        tracing::debug!(
            actual_w = info.width,
            actual_h = info.height,
            expected_w,
            expected_h,
            "decoded MJPEG dimensions differ from requested"
        );
    }
    match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => Ok(pixels),
        jpeg_decoder::PixelFormat::L8 => {
            let mut rgb = Vec::with_capacity(pixels.len() * 3);
            for y in pixels {
                rgb.extend_from_slice(&[y, y, y]);
            }
            Ok(rgb)
        }
        other => bail!("unsupported JPEG pixel format: {other:?}"),
    }
}

fn decode_yuyv_to_rgb(
    data: &[u8],
    width: u32,
    height: u32,
    reuse_buf: Option<Vec<u8>>,
) -> Result<Vec<u8>> {
    let expected_len = (width as usize) * (height as usize) * 2;
    if data.len() < expected_len {
        bail!(
            "YUYV frame too small: got {} bytes, expected {}",
            data.len(),
            expected_len
        );
    }

    let out_len = (width as usize) * (height as usize) * 3;
    let mut rgb = reuse_buf.unwrap_or_default();
    rgb.resize(out_len, 0);
    let clamp = |v: i32| -> u8 { v.clamp(0, 255) as u8 };

    for (chunk, out_pair) in data[..expected_len]
        .chunks_exact(4)
        .zip(rgb.chunks_exact_mut(6))
    {
        let y0 = chunk[0] as i32 - 16;
        let u = chunk[1] as i32 - 128;
        let y1 = chunk[2] as i32 - 16;
        let v = chunk[3] as i32 - 128;

        let c0 = 298 * y0;
        let c1 = 298 * y1;
        let r_add = 409 * v + 128;
        let g_add = -100 * u - 208 * v + 128;
        let b_add = 516 * u + 128;

        out_pair[0] = clamp((c0 + r_add) >> 8);
        out_pair[1] = clamp((c0 + g_add) >> 8);
        out_pair[2] = clamp((c0 + b_add) >> 8);
        out_pair[3] = clamp((c1 + r_add) >> 8);
        out_pair[4] = clamp((c1 + g_add) >> 8);
        out_pair[5] = clamp((c1 + b_add) >> 8);
    }

    Ok(rgb)
}
