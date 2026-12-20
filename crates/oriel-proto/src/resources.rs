//! Lightweight per-process CPU, RAM, GPU, and VRAM sampling on Linux (`/proc/self`).

use std::collections::HashMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};

/// Process resource usage reported for Oriel (server or client).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResourceUsage {
    /// Process CPU usage in percent (`100.0` = one full CPU core).
    pub cpu_percent: f32,
    /// Resident set size (`VmRSS`) in bytes.
    pub ram_bytes: u64,
    /// Best-effort per-process GPU engine busy percent (`0.0..=100.0`), if exposed by DRM fdinfo.
    pub gpu_percent: Option<f32>,
    /// Best-effort per-process VRAM bytes, if exposed by DRM fdinfo.
    pub vram_bytes: Option<u64>,
}

impl Default for ResourceUsage {
    fn default() -> Self {
        Self {
            cpu_percent: 0.0,
            ram_bytes: 0,
            gpu_percent: None,
            vram_bytes: None,
        }
    }
}

/// Stateful sampler that computes CPU% and GPU% from consecutive `/proc/self` deltas.
#[derive(Default)]
pub struct ResourceSampler {
    prev_at: Option<Instant>,
    prev_cpu_ticks: Option<u64>,
    prev_gpu_ns: Option<u64>,
    ticks_per_sec: f64,
}

impl ResourceSampler {
    pub fn new() -> Self {
        #[cfg(target_os = "linux")]
        let ticks_per_sec = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
        #[cfg(not(target_os = "linux"))]
        let ticks_per_sec = 100.0;
        Self {
            prev_at: None,
            prev_cpu_ticks: None,
            prev_gpu_ns: None,
            ticks_per_sec,
        }
    }

    pub fn sample(&mut self) -> ResourceUsage {
        let now = Instant::now();
        let dt_secs = self
            .prev_at
            .map(|p| now.saturating_duration_since(p).as_secs_f64())
            .unwrap_or(0.0);
        self.prev_at = Some(now);

        let ram_bytes = read_vm_rss_bytes();
        let cur_cpu_ticks = read_proc_cpu_ticks();
        let cpu_percent = match (self.prev_cpu_ticks, cur_cpu_ticks) {
            (Some(prev), Some(cur)) if dt_secs > 0.05 => {
                let d_ticks = cur.saturating_sub(prev) as f64;
                ((d_ticks / self.ticks_per_sec) / dt_secs * 100.0).max(0.0) as f32
            }
            _ => 0.0,
        };
        self.prev_cpu_ticks = cur_cpu_ticks;

        let (cur_gpu_ns, vram_bytes) = read_drm_fdinfo_totals();
        let gpu_percent = match (self.prev_gpu_ns, cur_gpu_ns) {
            (Some(prev), Some(cur)) if dt_secs > 0.05 => {
                let d_ns = cur.saturating_sub(prev) as f64;
                let pct = (d_ns / (dt_secs * 1e9) * 100.0).clamp(0.0, 100.0);
                Some(pct as f32)
            }
            _ => None,
        };
        self.prev_gpu_ns = cur_gpu_ns;

        ResourceUsage {
            cpu_percent,
            ram_bytes,
            gpu_percent,
            vram_bytes,
        }
    }
}

fn read_proc_cpu_ticks() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/stat").ok()?;
    parse_proc_stat_cpu_ticks(&text)
}

fn parse_proc_stat_cpu_ticks(text: &str) -> Option<u64> {
    // Process name in parentheses may contain spaces or `)`; split after the last `)`.
    let after_comm = text.rsplit_once(')')?.1;
    let mut fields = after_comm.split_whitespace();
    // After `(comm)`: field 0 is state, 11 is utime, 12 is stime.
    let utime: u64 = fields.nth(11)?.parse().ok()?;
    let stime: u64 = fields.next()?.parse().ok()?;
    Some(utime.saturating_add(stime))
}

fn read_vm_rss_bytes() -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    parse_vm_rss_bytes(&text)
}

fn parse_vm_rss_bytes(text: &str) -> u64 {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let mut parts = rest.split_whitespace();
            let val: u64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            let unit = parts.next().unwrap_or("kB");
            return scale_unit_bytes(val, unit);
        }
    }
    0
}

fn scale_unit_bytes(val: u64, unit: &str) -> u64 {
    match unit {
        "B" | "bytes" => val,
        "kB" | "KiB" | "KB" => val.saturating_mul(1024),
        "MB" | "MiB" => val.saturating_mul(1024 * 1024),
        "GB" | "GiB" => val.saturating_mul(1024 * 1024 * 1024),
        _ => val,
    }
}

/// Reads per-process GPU engine nanoseconds and VRAM bytes from `/proc/self/fdinfo/*`,
/// deduplicating by `drm-client-id` so duplicated fds for the same DRM client aren't double-counted.
fn read_drm_fdinfo_totals() -> (Option<u64>, Option<u64>) {
    let Ok(entries) = std::fs::read_dir("/proc/self/fdinfo") else {
        return (None, None);
    };
    let mut clients: HashMap<String, (Option<u64>, Option<u64>)> = HashMap::new();
    for entry in entries.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        if let Some((cid, gpu_ns, vram)) = parse_drm_fdinfo(&text) {
            let slot = clients.entry(cid).or_insert((None, None));
            if let Some(ns) = gpu_ns {
                slot.0 = Some(slot.0.map_or(ns, |prev| prev.max(ns)));
            }
            if let Some(vb) = vram {
                slot.1 = Some(slot.1.map_or(vb, |prev| prev.max(vb)));
            }
        }
    }
    let mut total_ns: Option<u64> = None;
    let mut total_vram: Option<u64> = None;
    for (ns_opt, vram_opt) in clients.into_values() {
        if let Some(ns) = ns_opt {
            total_ns = Some(total_ns.unwrap_or(0).saturating_add(ns));
        }
        if let Some(vb) = vram_opt {
            total_vram = Some(total_vram.unwrap_or(0).saturating_add(vb));
        }
    }
    (total_ns, total_vram)
}

fn parse_drm_fdinfo(text: &str) -> Option<(String, Option<u64>, Option<u64>)> {
    let mut driver: Option<&str> = None;
    let mut client_id: Option<&str> = None;
    let mut engine_ns: Option<u64> = None;
    let mut vram_bytes: Option<u64> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("drm-driver:") {
            driver = Some(rest.trim());
        } else if let Some(rest) = line.strip_prefix("drm-client-id:") {
            client_id = Some(rest.trim());
        } else if let Some(rest) = line.strip_prefix("drm-engine-") {
            if let Some((_, val_str)) = rest.split_once(':') {
                let mut parts = val_str.split_whitespace();
                if let Some(ns) = parts.next().and_then(|s| s.parse::<u64>().ok()) {
                    if parts.next() == Some("ns") {
                        engine_ns = Some(engine_ns.unwrap_or(0).saturating_add(ns));
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("drm-memory-vram:") {
            let mut parts = rest.split_whitespace();
            if let Some(val) = parts.next().and_then(|s| s.parse::<u64>().ok()) {
                let unit = parts.next().unwrap_or("B");
                let bytes = scale_unit_bytes(val, unit);
                vram_bytes = Some(vram_bytes.map_or(bytes, |prev| prev.max(bytes)));
            }
        }
    }
    if driver.is_none() || (engine_ns.is_none() && vram_bytes.is_none()) {
        return None;
    }
    let key = format!("{}:{}", driver.unwrap_or(""), client_id.unwrap_or("0"));
    Some((key, engine_ns, vram_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_stat_with_spaces_and_parens_in_comm() {
        let line = "1234 (oriel (srv)) S 1 2 3 4 5 6 7 8 9 10 150 45 0 0 20 0";
        assert_eq!(parse_proc_stat_cpu_ticks(line), Some(195));
    }

    #[test]
    fn parses_vm_rss_in_kb() {
        let status = "Name:\toriel-server\nVmSize:\t500000 kB\nVmRSS:\t123456 kB\n";
        assert_eq!(parse_vm_rss_bytes(status), 123_456 * 1024);
    }

    #[test]
    fn parses_drm_fdinfo_engine_and_vram() {
        let fdinfo = "\
drm-driver:\tamdgpu
drm-client-id:\t42
drm-engine-gfx:\t1500000 ns
drm-engine-compute:\t500000 ns
drm-memory-vram:\t65536 KiB
";
        assert_eq!(
            parse_drm_fdinfo(fdinfo),
            Some((
                "amdgpu:42".to_string(),
                Some(2_000_000),
                Some(65_536 * 1024)
            ))
        );
    }
}
