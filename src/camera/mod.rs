#[cfg(target_os = "windows")]
mod nokhwa_backend;
#[cfg(target_os = "linux")]
mod v4l2_backend;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::config::CameraConfig;

#[derive(Debug, Clone)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub captured_at: Instant,
}

pub trait CameraSource: Send {
    fn next_frame(&mut self, timeout: Duration) -> Result<Option<Frame>>;
    fn next_frame_into(
        &mut self,
        timeout: Duration,
        _reuse_buf: Option<Vec<u8>>,
    ) -> Result<Option<Frame>> {
        self.next_frame(timeout)
    }
    fn resolution(&self) -> (u32, u32);
}

pub fn open_camera(cfg: &CameraConfig) -> Result<Box<dyn CameraSource>> {
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(v4l2_backend::V4l2Camera::open(cfg)?))
    }
    #[cfg(target_os = "windows")]
    {
        Ok(Box::new(nokhwa_backend::NokhwaCamera::open(cfg)?))
    }
}

#[derive(Default)]
struct MailboxInner {
    latest: Option<Frame>,
    recycled_rgb: Option<Vec<u8>>,
    closed: bool,
    dropped_frames: u64,
}

/// Bounded single-slot latest-frame mailbox (drop-oldest on overwrite).
pub struct FrameMailbox {
    inner: Mutex<MailboxInner>,
    ready: Condvar,
}

impl FrameMailbox {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(MailboxInner::default()),
            ready: Condvar::new(),
        }
    }

    /// Push a newly captured frame, overwriting any unread older frame.
    /// Returns true if an older frame was dropped.
    pub fn push(&self, frame: Frame) -> bool {
        let mut guard = self.inner.lock().expect("mailbox mutex poisoned");
        if guard.closed {
            return false;
        }
        let dropped = guard.latest.is_some();
        if dropped {
            guard.dropped_frames += 1;
        }
        if let Some(old) = guard.latest.replace(frame) {
            guard.recycled_rgb = Some(old.rgb);
        }
        self.ready.notify_one();
        dropped
    }

    pub fn recycle(&self, buf: Vec<u8>) {
        let mut guard = self.inner.lock().expect("mailbox mutex poisoned");
        guard.recycled_rgb = Some(buf);
    }

    pub fn take_recycled(&self) -> Option<Vec<u8>> {
        self.inner
            .lock()
            .expect("mailbox mutex poisoned")
            .recycled_rgb
            .take()
    }

    /// Wait up to `timeout` for the latest frame. Returns None on timeout or close.
    pub fn take_timeout(&self, timeout: Duration) -> Option<Frame> {
        let mut guard = self.inner.lock().expect("mailbox mutex poisoned");
        let deadline = Instant::now() + timeout;
        while guard.latest.is_none() && !guard.closed {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            let (new_guard, wait_res) = self
                .ready
                .wait_timeout(guard, remaining)
                .expect("mailbox mutex poisoned");
            guard = new_guard;
            if wait_res.timed_out() && guard.latest.is_none() {
                return None;
            }
        }
        guard.latest.take()
    }

    pub fn close(&self) {
        let mut guard = self.inner.lock().expect("mailbox mutex poisoned");
        guard.closed = true;
        self.ready.notify_all();
    }

    pub fn dropped_frames(&self) -> u64 {
        self.inner
            .lock()
            .expect("mailbox mutex poisoned")
            .dropped_frames
    }
}

impl Default for FrameMailbox {
    fn default() -> Self {
        Self::new()
    }
}

pub fn spawn_capture_thread(
    mut camera: Box<dyn CameraSource>,
    mailbox: Arc<FrameMailbox>,
    stop: Arc<AtomicBool>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("capture".to_string())
        .spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let reuse = mailbox.take_recycled();
                match camera.next_frame_into(Duration::from_millis(50), reuse) {
                    Ok(Some(frame)) => {
                        mailbox.push(frame);
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tracing::error!(error = %err, "camera capture error");
                        stop.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }
            mailbox.close();
        })
        .expect("failed to spawn camera capture thread")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_frame(tag: u8) -> Frame {
        Frame {
            width: 2,
            height: 2,
            rgb: vec![tag; 12],
            captured_at: Instant::now(),
        }
    }

    #[test]
    fn mailbox_drops_oldest_frame_on_overwrite() {
        let mailbox = FrameMailbox::new();
        assert!(!mailbox.push(dummy_frame(1)));
        assert!(mailbox.push(dummy_frame(2)));
        assert!(mailbox.push(dummy_frame(3)));

        assert_eq!(mailbox.dropped_frames(), 2);
        let got = mailbox
            .take_timeout(Duration::from_millis(20))
            .expect("latest frame must be available");
        assert_eq!(got.rgb[0], 3);
        assert!(mailbox.take_timeout(Duration::from_millis(5)).is_none());
    }

    #[test]
    fn mailbox_close_wakes_waiter_cleanly() {
        let mailbox = Arc::new(FrameMailbox::new());
        let waiter_mb = Arc::clone(&mailbox);
        let handle = thread::spawn(move || waiter_mb.take_timeout(Duration::from_secs(2)));
        thread::sleep(Duration::from_millis(10));
        mailbox.close();
        assert!(handle.join().unwrap().is_none());
    }
}
