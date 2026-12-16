use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, Default)]
pub struct StageSample {
    pub capture_ms: f64,
    pub infer_ms: f64,
    pub control_ms: f64,
    pub inject_ms: f64,
    pub overlay_ms: f64,
    pub total_e2e_ms: f64,
    pub used_palm_detector: bool,
    pub hand_detected: bool,
    pub is_grace_frame: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StagePercentiles {
    pub p50: f64,
    pub p95: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MetricsSummary {
    pub fps: f64,
    pub dropped: u64,
    pub hands_seen: u64,
    pub grace_frames: u64,
    pub palm_pct: f64,
    pub capture: StagePercentiles,
    pub infer: StagePercentiles,
    pub control: StagePercentiles,
    pub inject: StagePercentiles,
    pub overlay: StagePercentiles,
    pub total_e2e: StagePercentiles,
}

/// Fixed-capacity ring buffer collecting 5-stage pipeline latencies and rolling FPS.
pub struct PipelineMetrics {
    samples: Vec<StageSample>,
    capacity: usize,
    head: usize,
    count: usize,
    scratch: Vec<f64>,
    window_start: Instant,
    window_frames: u64,
    window_hands_seen: u64,
    window_grace_frames: u64,
    window_palm_runs: u64,
    prev_dropped: u64,
}

impl PipelineMetrics {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            samples: vec![StageSample::default(); cap],
            capacity: cap,
            head: 0,
            count: 0,
            scratch: Vec::with_capacity(cap),
            window_start: Instant::now(),
            window_frames: 0,
            window_hands_seen: 0,
            window_grace_frames: 0,
            window_palm_runs: 0,
            prev_dropped: 0,
        }
    }

    pub fn push(&mut self, sample: StageSample) {
        self.samples[self.head] = sample;
        self.head = (self.head + 1) % self.capacity;
        if self.count < self.capacity {
            self.count += 1;
        }
        self.window_frames += 1;
        if sample.used_palm_detector {
            self.window_palm_runs += 1;
        }
        if sample.hand_detected {
            self.window_hands_seen += 1;
        }
        if sample.is_grace_frame {
            self.window_grace_frames += 1;
        }
    }

    pub fn window_elapsed(&self) -> Duration {
        self.window_start.elapsed()
    }

    /// Snapshot rolling window FPS and ring-buffer p50/p95 stage percentiles without heap allocation.
    pub fn snapshot(&mut self, total_dropped: u64, reset_window: bool) -> MetricsSummary {
        let elapsed = self.window_start.elapsed().as_secs_f64().max(1e-6);
        let fps = self.window_frames as f64 / elapsed;
        let dropped = total_dropped.saturating_sub(self.prev_dropped);
        let palm_pct = if self.window_frames > 0 {
            (self.window_palm_runs as f64 / self.window_frames as f64) * 100.0
        } else {
            0.0
        };

        let capture = self.percentiles(|s| s.capture_ms);
        let infer = self.percentiles(|s| s.infer_ms);
        let control = self.percentiles(|s| s.control_ms);
        let inject = self.percentiles(|s| s.inject_ms);
        let overlay = self.percentiles(|s| s.overlay_ms);
        let total_e2e = self.percentiles(|s| s.total_e2e_ms);

        let summary = MetricsSummary {
            fps,
            dropped,
            hands_seen: self.window_hands_seen,
            grace_frames: self.window_grace_frames,
            palm_pct,
            capture,
            infer,
            control,
            inject,
            overlay,
            total_e2e,
        };

        if reset_window {
            self.prev_dropped = total_dropped;
            self.window_start = Instant::now();
            self.window_frames = 0;
            self.window_hands_seen = 0;
            self.window_grace_frames = 0;
            self.window_palm_runs = 0;
        }

        summary
    }

    fn percentiles<F>(&mut self, extract: F) -> StagePercentiles
    where
        F: Fn(&StageSample) -> f64,
    {
        if self.count == 0 {
            return StagePercentiles::default();
        }
        self.scratch.clear();
        for i in 0..self.count {
            self.scratch.push(extract(&self.samples[i]));
        }
        self.scratch.sort_by(f64::total_cmp);
        let n = self.scratch.len();
        let p50 = self.scratch[((n - 1) * 50) / 100];
        let p95 = self.scratch[((n - 1) * 95) / 100];
        StagePercentiles { p50, p95 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_computes_percentiles_and_palm_percentage() {
        let mut metrics = PipelineMetrics::new(10);
        for i in 1..=20 {
            metrics.push(StageSample {
                capture_ms: 1.0,
                infer_ms: i as f64,
                control_ms: 0.2,
                inject_ms: 0.1,
                overlay_ms: 0.0,
                total_e2e_ms: i as f64 + 1.3,
                used_palm_detector: i % 4 == 0,
                hand_detected: true,
                is_grace_frame: false,
            });
        }

        // Last 10 samples in ring buffer are infer_ms = 11..=20
        let summary = metrics.snapshot(3, true);
        assert_eq!(summary.dropped, 3);
        assert_eq!(summary.hands_seen, 20);
        assert!((summary.palm_pct - 25.0).abs() < 1e-6);
        assert!((summary.infer.p50 - 15.0).abs() < 1e-6);
        assert!((summary.infer.p95 - 19.0).abs() < 1e-6);

        // After reset, window counters start fresh
        let next = metrics.snapshot(5, false);
        assert_eq!(next.dropped, 2);
        assert_eq!(next.hands_seen, 0);
    }
}
