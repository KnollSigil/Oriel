//! Async token-bucket byte rate limiter shared by video streaming and file transfers.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

struct BucketState {
    next_free: Instant,
}

/// Thread-safe token-bucket rate limiter in bytes per second (`0` = unlimited).
///
/// Tracks the earliest instant at which the next send is permitted. Concurrent callers
/// reserve consecutive slots without holding the mutex across `sleep`.
pub struct RateLimiter {
    rate_bps: AtomicU64,
    state: Mutex<BucketState>,
}

impl Default for RateLimiter {
    fn default() -> Self {
        Self::new(0)
    }
}

impl RateLimiter {
    pub fn new(rate_bps: u64) -> Self {
        Self {
            rate_bps: AtomicU64::new(rate_bps),
            state: Mutex::new(BucketState {
                next_free: Instant::now(),
            }),
        }
    }

    pub fn set_rate_bps(&self, rate_bps: u64) {
        let prev = self.rate_bps.swap(rate_bps, Ordering::Relaxed);
        if rate_bps == 0 || rate_bps > prev {
            // Reset queued debt immediately when unlimited or raised so streams recover right away.
            if let Ok(mut st) = self.state.lock() {
                st.next_free = Instant::now();
            }
        }
    }

    pub fn rate_bps(&self) -> u64 {
        self.rate_bps.load(Ordering::Relaxed)
    }

    /// Wait until `bytes` fits within the configured byte rate and return how long we waited.
    /// Returns immediately with `Duration::ZERO` when unlimited (`rate_bps == 0`).
    pub async fn acquire(&self, bytes: usize) -> Duration {
        let wait = self.reserve(bytes);
        if !wait.is_zero() {
            tokio::time::sleep(wait).await;
        }
        wait
    }

    fn reserve(&self, bytes: usize) -> Duration {
        let rate = self.rate_bps.load(Ordering::Relaxed);
        if rate == 0 || bytes == 0 {
            return Duration::ZERO;
        }
        let now = Instant::now();
        // Allow up to 100 ms of burst slack before pacing kicks in, keeping interactive frames
        // smooth without letting sustained transfers spike past the cap.
        let burst = Duration::from_millis(100);
        let cost = Duration::from_secs_f64((bytes as f64) / (rate as f64));
        // Cap a single reservation at 500 ms so a very large frame never freezes a stream
        // if the user picks a very low limit.
        let cost = cost.min(Duration::from_millis(500));
        let mut st = self.state.lock().unwrap();
        let floor = now.checked_sub(burst).unwrap_or(now);
        if st.next_free < floor {
            st.next_free = floor;
        }
        let target = st.next_free;
        st.next_free = target + cost;
        target.saturating_duration_since(now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unlimited_and_zero_bytes_never_wait() {
        let rl = RateLimiter::new(0);
        assert_eq!(rl.reserve(10_000_000), Duration::ZERO);
        rl.set_rate_bps(1_000_000);
        assert_eq!(rl.reserve(0), Duration::ZERO);
    }

    #[test]
    fn sustained_reservations_pace_after_burst() {
        let rl = RateLimiter::new(1_000_000); // 1 MB/s
                                              // Burst allowance absorbs the first 100 KB without waiting.
        assert_eq!(rl.reserve(100_000), Duration::ZERO);
        // Subsequent 100 KB waits ~100 ms.
        let w = rl.reserve(100_000);
        assert!(
            w >= Duration::from_millis(80) && w <= Duration::from_millis(120),
            "{w:?}"
        );
        // Removing the limit clears queued debt immediately.
        rl.set_rate_bps(0);
        assert_eq!(rl.reserve(1_000_000), Duration::ZERO);
    }
}
