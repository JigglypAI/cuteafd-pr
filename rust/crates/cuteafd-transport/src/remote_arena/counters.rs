//! InfiniBand / RoCE sysfs + netdev PFC counter snapshots and trial delta computation
//! for RemoteArena G0 congestion and A/B diagnosis (RFC #425 R2 §§6–7, I7).
//!
//! Captures:
//! - Standard IB port counters (`/sys/class/infiniband/<dev>/ports/<port>/counters/*`)
//! - Hardware RoCE/congestion counters (`/sys/class/infiniband/<dev>/ports/<port>/hw_counters/*`)
//! - Netdev PFC/pause/error counters (`/sys/class/net/<ndev>/{statistics,hw_counters}/*`
//!   plus `SIOCETHTOOL` per-priority pause counters via `crate::bond::pause_counters` on live `/sys`)
//!
//! Missing or unreadable counters stay absent (`None` in typed highlights, omitted from maps)
//! rather than being fabricated as zero, and any counter decrease (`after < before`) is recorded
//! explicitly in `reset_counters`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use thiserror::Error;

/// Typed errors for sysfs counter reading and delta computation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CounterError {
    #[error("invalid RDMA device name `{device}`")]
    InvalidDevice { device: String },
    #[error("RDMA port path not found: {path}")]
    PortNotFound { path: String },
    #[error("counter snapshots refer to different ports: {before_dev}:{before_port} vs {after_dev}:{after_port}")]
    PortMismatch {
        before_dev: String,
        before_port: u32,
        after_dev: String,
        after_port: u32,
    },
}

/// Raw snapshot of one RDMA port's sysfs `counters/*`, `hw_counters/*`, and mapped netdev
/// PFC/pause/error counters at one point in time.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortCounterSnapshot {
    pub device: String,
    pub port: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub netdevs: Vec<String>,
    /// Raw numeric values from `ports/<port>/counters/*` (note: `port_xmit_data` and
    /// `port_rcv_data` are raw 4-byte IB words as exported by the kernel).
    pub counters: BTreeMap<String, u64>,
    /// Raw numeric values from `ports/<port>/hw_counters/*`.
    pub hw_counters: BTreeMap<String, u64>,
    /// Raw numeric PFC / pause / RoCE / error counters from mapped netdevs
    /// (pause/PFC keys preserve source identity as `sysfs:<ndev>:<stat>` or `ethtool:<ndev>:<stat>`).
    pub netdev_counters: BTreeMap<String, u64>,
    /// Selected collection source for per-priority PFC frame counters (`sysfs:<ndev>`,
    /// `ethtool:<ndev>`, or `mixed:<ndev>` when sysfs provides a partial subset supplemented
    /// with missing priorities/directions from ethtool).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pfc_source: Option<String>,
}

/// Highlighted G0 diagnostic counter deltas for congestion / PFC / ECN / out-of-sequence analysis.
/// Any counter absent on the host (or reset during the interval) remains `None`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct G0CounterHighlights {
    /// `4 * delta(port_xmit_data)` (bytes; IB `port_xmit_data` counts 4-byte words).
    pub port_xmit_bytes: Option<u64>,
    /// `4 * delta(port_rcv_data)` (bytes; IB `port_rcv_data` counts 4-byte words).
    pub port_rcv_bytes: Option<u64>,
    pub port_xmit_data_words: Option<u64>,
    pub port_rcv_data_words: Option<u64>,
    pub port_xmit_packets: Option<u64>,
    pub port_rcv_packets: Option<u64>,
    pub port_xmit_wait: Option<u64>,
    pub port_xmit_discards: Option<u64>,
    pub port_rcv_errors: Option<u64>,
    pub np_ecn_marked_roce_packets: Option<u64>,
    pub rp_cnp_handled: Option<u64>,
    pub np_cnp_sent: Option<u64>,
    pub rp_cnp_ignored: Option<u64>,
    pub out_of_sequence: Option<u64>,
    pub packet_seq_err: Option<u64>,
    pub implied_nak_seq_err: Option<u64>,
    pub rnr_nak_retry_err: Option<u64>,
    pub local_ack_timeout_err: Option<u64>,
    pub rx_write_requests: Option<u64>,
    pub rx_read_requests: Option<u64>,
    pub duplicate_request: Option<u64>,
    pub out_of_buffer: Option<u64>,
    pub roce_adp_retrans: Option<u64>,
    pub roce_adp_retrans_to: Option<u64>,
    pub roce_slow_restart: Option<u64>,
    pub roce_slow_restart_cnps: Option<u64>,
    pub roce_slow_restart_trans: Option<u64>,
    pub req_cqe_error: Option<u64>,
    pub resp_cqe_error: Option<u64>,
    /// Sum across known per-priority RX PFC frame counters (`rx_prio<N>_pause`, excluding
    /// duration/transition/octets/aggregate pause stats) when any are present from a matching source.
    pub pfc_rx_pause_total: Option<u64>,
    /// Sum across known per-priority TX PFC frame counters (`tx_prio<N>_pause`, excluding
    /// duration/transition/octets/aggregate pause stats) when any are present from a matching source.
    pub pfc_tx_pause_total: Option<u64>,
    /// Individual raw per-priority / netdev PFC and pause deltas (source-qualified keys).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pfc_counters: BTreeMap<String, u64>,
}

/// Exact per-trial counter delta between two [`PortCounterSnapshot`] readings.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortCounterDelta {
    pub device: String,
    pub port: u32,
    pub highlights: G0CounterHighlights,
    pub counters: BTreeMap<String, u64>,
    pub hw_counters: BTreeMap<String, u64>,
    pub netdev_counters: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reset_counters: Vec<String>,
    /// Populated when `before` and `after` collected per-priority PFC frame counters from different
    /// netdevs or collection sources (e.g., `sysfs:eth0 -> sysfs:eth1`, `sysfs:eth0 -> ethtool:eth0`,
    /// or a per-key source flip between `sysfs` and `ethtool` within `mixed:<ndev>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pfc_source_mismatch: Option<String>,
}

fn valid_sysfs_component(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
}

fn read_u64_dir(dir: &Path) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Ok(text) = fs::read_to_string(entry.path()) {
            if let Ok(val) = text.trim().parse::<u64>() {
                out.insert(name, val);
            }
        }
    }
    out
}

fn is_diagnostic_netdev_stat(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("pause")
        || lower.contains("pfc")
        || lower.contains("ecn")
        || lower.contains("roce")
        || matches!(
            lower.as_str(),
            "rx_errors" | "tx_errors" | "rx_dropped" | "tx_dropped" | "rx_fifo_errors" | "tx_fifo_errors"
        )
}

/// Extracts the raw leaf statistic name from a source-qualified (`sysfs:<ndev>:<stat>`,
/// `ethtool:<ndev>:<stat>`) or slash-separated (`<ndev>/<stat>`, `pfc/<stat>`) netdev key.
fn stat_leaf_name(key: &str) -> &str {
    let after_colon = key.rsplit(':').next().unwrap_or(key);
    after_colon.rsplit('/').next().unwrap_or(after_colon)
}

fn parse_prio_pause_stat(stat: &str, prefix: &str) -> bool {
    let lower = stat.to_ascii_lowercase();
    let Some(rest) = lower.strip_prefix(prefix) else {
        return false;
    };
    let Some(prio) = rest.strip_suffix("_pause") else {
        return false;
    };
    !prio.is_empty() && prio.bytes().all(|b| b.is_ascii_digit())
}

/// True iff `key` refers to a known per-priority RX PFC frame counter (`rx_prio<N>_pause`),
/// explicitly excluding `*_duration`, `*_transition`, `*_octets`, and aggregate pause stats.
fn is_rx_pfc_frame_key(key: &str) -> bool {
    parse_prio_pause_stat(stat_leaf_name(key), "rx_prio")
}

/// True iff `key` refers to a known per-priority TX PFC frame counter (`tx_prio<N>_pause`),
/// explicitly excluding `*_duration`, `*_transition`, `*_octets`, and aggregate pause stats.
fn is_tx_pfc_frame_key(key: &str) -> bool {
    parse_prio_pause_stat(stat_leaf_name(key), "tx_prio")
}

fn is_per_priority_pfc_frame_key(key: &str) -> bool {
    is_rx_pfc_frame_key(key) || is_tx_pfc_frame_key(key)
}

/// True iff `leaves` (lowercased stat names) covers all 16 IEEE 802.1Qbb per-priority PFC frame
/// counters (`rx_prio0..7_pause` and `tx_prio0..7_pause`).
fn has_complete_pfc_coverage(leaves: &BTreeSet<String>) -> bool {
    if leaves.len() < 16 {
        return false;
    }
    (0..8).all(|prio| {
        leaves.contains(&format!("rx_prio{prio}_pause"))
            && leaves.contains(&format!("tx_prio{prio}_pause"))
    })
}

/// Reads sysfs IB/RoCE and netdev PFC/pause counters for `(device, port)` from the real `/sys` tree.
pub fn read_port_counters(device: &str, port: u32) -> Result<PortCounterSnapshot, CounterError> {
    read_port_counters_from(Path::new("/sys"), device, port, true)
}

/// Reads sysfs IB/RoCE and netdev PFC/pause counters for `(device, port)` under an arbitrary
/// `sys_root` (e.g. a synthetic fixture tree in unit tests). When `allow_ethtool` is true and
/// `sys_root == Path::new("/sys")`, supplements missing per-priority `rx_prio<N>_pause` /
/// `tx_prio<N>_pause` frame counters via `SIOCETHTOOL` (`crate::bond::pause_counters`) whenever
/// sysfs omits all or a subset of the 16 priority/direction counters, without double-counting
/// any key already present in sysfs.
pub fn read_port_counters_from(
    sys_root: &Path,
    device: &str,
    port: u32,
    allow_ethtool: bool,
) -> Result<PortCounterSnapshot, CounterError> {
    if allow_ethtool && sys_root == Path::new("/sys") {
        read_port_counters_with_fallback(
            sys_root,
            device,
            port,
            Some(|ndev: &str| crate::bond::pause_counters(ndev).map_err(|e| e.to_string())),
        )
    } else {
        read_port_counters_with_fallback::<fn(&str) -> Result<BTreeMap<String, u64>, String>>(
            sys_root,
            device,
            port,
            None,
        )
    }
}

fn read_port_counters_with_fallback<F>(
    sys_root: &Path,
    device: &str,
    port: u32,
    ethtool_fallback: Option<F>,
) -> Result<PortCounterSnapshot, CounterError>
where
    F: Fn(&str) -> Result<BTreeMap<String, u64>, String>,
{
    if !valid_sysfs_component(device) || port == 0 {
        return Err(CounterError::InvalidDevice {
            device: device.to_owned(),
        });
    }
    let port_dir = sys_root
        .join("class/infiniband")
        .join(device)
        .join("ports")
        .join(port.to_string());
    if !port_dir.is_dir() {
        return Err(CounterError::PortNotFound {
            path: port_dir.display().to_string(),
        });
    }

    let state = fs::read_to_string(port_dir.join("state"))
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let rate = fs::read_to_string(port_dir.join("rate"))
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    let counters = read_u64_dir(&port_dir.join("counters"));
    let hw_counters = read_u64_dir(&port_dir.join("hw_counters"));

    let mut netdevs_set = BTreeSet::new();
    if let Ok(entries) = fs::read_dir(port_dir.join("gid_attrs/ndevs")) {
        for entry in entries.flatten() {
            if let Ok(raw) = fs::read_to_string(entry.path()) {
                let name = raw.trim();
                if valid_sysfs_component(name) {
                    netdevs_set.insert(name.to_owned());
                }
            }
        }
    }
    let netdevs: Vec<String> = netdevs_set.into_iter().collect();

    let mut netdev_counters = BTreeMap::new();
    let net_root = sys_root.join("class/net");
    let mut pfc_source: Option<String> = None;

    for ndev in &netdevs {
        let mut sysfs_prio_pfc = BTreeMap::new();
        let mut sysfs_prio_leaves = BTreeSet::new();
        for subdir in ["statistics", "hw_counters"] {
            let dir = net_root.join(ndev).join(subdir);
            for (k, v) in read_u64_dir(&dir) {
                if !is_diagnostic_netdev_stat(&k) {
                    continue;
                }
                let lower = k.to_ascii_lowercase();
                if is_per_priority_pfc_frame_key(&k) {
                    sysfs_prio_pfc.insert(format!("sysfs:{ndev}:{k}"), v);
                    sysfs_prio_leaves.insert(lower);
                } else if lower.contains("pause") || lower.contains("pfc") {
                    // Retain aggregate pause / duration / transition stats separately under
                    // explicit source-qualified keys; never let them block ethtool PFC frames.
                    netdev_counters.insert(format!("sysfs:{ndev}:{k}"), v);
                } else {
                    netdev_counters.insert(format!("{ndev}/{k}"), v);
                }
            }
        }

        if pfc_source.is_none() {
            let mut ethtool_prio_pfc = BTreeMap::new();
            // Whenever sysfs does not cover all 16 per-priority rx/tx PFC frame counters,
            // query ethtool and supplement ONLY missing priority/direction keys so existing
            // sysfs keys are never double-counted.
            if !has_complete_pfc_coverage(&sysfs_prio_leaves) {
                if let Some(ref fallback) = ethtool_fallback {
                    if let Ok(ethtool_stats) = fallback(ndev) {
                        for (raw_k, v) in ethtool_stats {
                            let stat = raw_k.strip_prefix("pfc/").unwrap_or(&raw_k);
                            let key = format!("ethtool:{ndev}:{stat}");
                            if is_per_priority_pfc_frame_key(stat) {
                                if !sysfs_prio_leaves.contains(&stat.to_ascii_lowercase()) {
                                    ethtool_prio_pfc.insert(key, v);
                                }
                            } else {
                                netdev_counters.insert(key, v);
                            }
                        }
                    }
                }
            }

            // Multiple GID/netdev aliases can expose the same physical PFC table; take once
            // while preserving exact per-key source identity (`sysfs:<ndev>:<stat>` vs
            // `ethtool:<ndev>:<stat>`).
            match (!sysfs_prio_pfc.is_empty(), !ethtool_prio_pfc.is_empty()) {
                (true, true) => {
                    netdev_counters.extend(sysfs_prio_pfc);
                    netdev_counters.extend(ethtool_prio_pfc);
                    pfc_source = Some(format!("mixed:{ndev}"));
                }
                (true, false) => {
                    netdev_counters.extend(sysfs_prio_pfc);
                    pfc_source = Some(format!("sysfs:{ndev}"));
                }
                (false, true) => {
                    netdev_counters.extend(ethtool_prio_pfc);
                    pfc_source = Some(format!("ethtool:{ndev}"));
                }
                (false, false) => {}
            }
        }
    }

    Ok(PortCounterSnapshot {
        device: device.to_owned(),
        port,
        state,
        rate,
        netdevs,
        counters,
        hw_counters,
        netdev_counters,
        pfc_source,
    })
}

fn diff_map(
    prefix: &str,
    before: &BTreeMap<String, u64>,
    after: &BTreeMap<String, u64>,
    resets: &mut Vec<String>,
) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for (k, &after_val) in after {
        let Some(&before_val) = before.get(k) else {
            continue;
        };
        if let Some(delta) = after_val.checked_sub(before_val) {
            out.insert(k.clone(), delta);
        } else {
            resets.push(if prefix.is_empty() {
                k.clone()
            } else {
                format!("{prefix}/{k}")
            });
        }
    }
    out
}

fn sum_matching<'a>(
    entries: impl Iterator<Item = (&'a String, &'a u64)>,
    pred: impl Fn(&str) -> bool,
) -> Option<u64> {
    let mut found = false;
    let mut sum = 0u64;
    for (k, &v) in entries {
        if pred(k) {
            found = true;
            sum = sum.saturating_add(v);
        }
    }
    found.then_some(sum)
}

impl PortCounterSnapshot {
    fn pfc_frame_key_sources(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for k in self.netdev_counters.keys() {
            if is_per_priority_pfc_frame_key(k) {
                let leaf = stat_leaf_name(k).to_ascii_lowercase();
                if let Some((prefix, _)) = k.rsplit_once(':') {
                    out.insert(leaf, prefix.to_owned());
                }
            }
        }
        out
    }

    fn effective_pfc_source(&self) -> Option<String> {
        if let Some(src) = &self.pfc_source {
            return Some(src.clone());
        }
        let mut prefixes = BTreeSet::new();
        for k in self.netdev_counters.keys() {
            if is_per_priority_pfc_frame_key(k) {
                if let Some((prefix, _)) = k.rsplit_once(':') {
                    prefixes.insert(prefix.to_owned());
                }
            }
        }
        match prefixes.len() {
            0 => None,
            1 => prefixes.into_iter().next(),
            _ => {
                let ndevs: BTreeSet<&str> = prefixes
                    .iter()
                    .filter_map(|p| p.split_once(':').map(|(_, ndev)| ndev))
                    .collect();
                if ndevs.len() == 1 {
                    Some(format!("mixed:{}", ndevs.into_iter().next().unwrap()))
                } else {
                    Some(prefixes.into_iter().collect::<Vec<_>>().join("+"))
                }
            }
        }
    }

    /// Computes exact per-counter deltas between `self` (before) and `after`.
    /// Records any decreasing counters in `reset_counters` without wrapping, and records
    /// `pfc_source_mismatch` when the per-priority PFC source/netdev (or any individual
    /// per-priority PFC key's source) changed between snapshots.
    pub fn delta(&self, after: &Self) -> Result<PortCounterDelta, CounterError> {
        if self.device != after.device || self.port != after.port {
            return Err(CounterError::PortMismatch {
                before_dev: self.device.clone(),
                before_port: self.port,
                after_dev: after.device.clone(),
                after_port: after.port,
            });
        }

        let before_pfc_src = self.effective_pfc_source();
        let after_pfc_src = after.effective_pfc_source();
        let pfc_source_mismatch = if before_pfc_src != after_pfc_src {
            Some(format!(
                "{} -> {}",
                before_pfc_src.as_deref().unwrap_or("absent"),
                after_pfc_src.as_deref().unwrap_or("absent")
            ))
        } else {
            let before_keys = self.pfc_frame_key_sources();
            let after_keys = after.pfc_frame_key_sources();
            let mut flipped = Vec::new();
            for (leaf, b_src) in &before_keys {
                if let Some(a_src) = after_keys.get(leaf) {
                    if b_src != a_src {
                        flipped.push(format!("{leaf}: {b_src} -> {a_src}"));
                    }
                }
            }
            if flipped.is_empty() {
                None
            } else {
                Some(format!("per-key source changed: {}", flipped.join(", ")))
            }
        };

        let mut reset_counters = Vec::new();
        let counters = diff_map("counters", &self.counters, &after.counters, &mut reset_counters);
        let hw_counters = diff_map(
            "hw_counters",
            &self.hw_counters,
            &after.hw_counters,
            &mut reset_counters,
        );
        let netdev_counters = diff_map(
            "netdev",
            &self.netdev_counters,
            &after.netdev_counters,
            &mut reset_counters,
        );

        let port_xmit_data_words = counters.get("port_xmit_data").copied();
        let port_rcv_data_words = counters.get("port_rcv_data").copied();
        let pfc_counters: BTreeMap<String, u64> = netdev_counters
            .iter()
            .filter(|(k, _)| {
                let lower = stat_leaf_name(k).to_ascii_lowercase();
                lower.contains("pause") || lower.contains("pfc")
            })
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        let pfc_rx_pause_total = sum_matching(pfc_counters.iter(), is_rx_pfc_frame_key);
        let pfc_tx_pause_total = sum_matching(pfc_counters.iter(), is_tx_pfc_frame_key);

        let highlights = G0CounterHighlights {
            port_xmit_bytes: port_xmit_data_words.map(|w| w.saturating_mul(4)),
            port_rcv_bytes: port_rcv_data_words.map(|w| w.saturating_mul(4)),
            port_xmit_data_words,
            port_rcv_data_words,
            port_xmit_packets: counters.get("port_xmit_packets").copied(),
            port_rcv_packets: counters.get("port_rcv_packets").copied(),
            port_xmit_wait: counters.get("port_xmit_wait").copied(),
            port_xmit_discards: counters.get("port_xmit_discards").copied(),
            port_rcv_errors: counters.get("port_rcv_errors").copied(),
            np_ecn_marked_roce_packets: hw_counters.get("np_ecn_marked_roce_packets").copied(),
            rp_cnp_handled: hw_counters.get("rp_cnp_handled").copied(),
            np_cnp_sent: hw_counters.get("np_cnp_sent").copied(),
            rp_cnp_ignored: hw_counters.get("rp_cnp_ignored").copied(),
            out_of_sequence: hw_counters.get("out_of_sequence").copied(),
            packet_seq_err: hw_counters.get("packet_seq_err").copied(),
            implied_nak_seq_err: hw_counters.get("implied_nak_seq_err").copied(),
            rnr_nak_retry_err: hw_counters.get("rnr_nak_retry_err").copied(),
            local_ack_timeout_err: hw_counters.get("local_ack_timeout_err").copied(),
            rx_write_requests: hw_counters.get("rx_write_requests").copied(),
            rx_read_requests: hw_counters.get("rx_read_requests").copied(),
            duplicate_request: hw_counters.get("duplicate_request").copied(),
            out_of_buffer: hw_counters.get("out_of_buffer").copied(),
            roce_adp_retrans: hw_counters.get("roce_adp_retrans").copied(),
            roce_adp_retrans_to: hw_counters.get("roce_adp_retrans_to").copied(),
            roce_slow_restart: hw_counters.get("roce_slow_restart").copied(),
            roce_slow_restart_cnps: hw_counters.get("roce_slow_restart_cnps").copied(),
            roce_slow_restart_trans: hw_counters.get("roce_slow_restart_trans").copied(),
            req_cqe_error: hw_counters.get("req_cqe_error").copied(),
            resp_cqe_error: hw_counters.get("resp_cqe_error").copied(),
            pfc_rx_pause_total,
            pfc_tx_pause_total,
            pfc_counters,
        };

        Ok(PortCounterDelta {
            device: self.device.clone(),
            port: self.port,
            highlights,
            counters,
            hw_counters,
            netdev_counters,
            reset_counters,
            pfc_source_mismatch,
        })
    }
}

/// Aggregates [`G0CounterHighlights`] across multiple trials (preserving `None` when a counter
/// was unavailable in every trial).
pub fn aggregate_highlights<'a>(
    items: impl IntoIterator<Item = &'a G0CounterHighlights>,
) -> G0CounterHighlights {
    fn add_opt(acc: &mut Option<u64>, v: Option<u64>) {
        if let Some(val) = v {
            *acc = Some(acc.unwrap_or(0).saturating_add(val));
        }
    }
    let mut out = G0CounterHighlights::default();
    for h in items {
        add_opt(&mut out.port_xmit_bytes, h.port_xmit_bytes);
        add_opt(&mut out.port_rcv_bytes, h.port_rcv_bytes);
        add_opt(&mut out.port_xmit_data_words, h.port_xmit_data_words);
        add_opt(&mut out.port_rcv_data_words, h.port_rcv_data_words);
        add_opt(&mut out.port_xmit_packets, h.port_xmit_packets);
        add_opt(&mut out.port_rcv_packets, h.port_rcv_packets);
        add_opt(&mut out.port_xmit_wait, h.port_xmit_wait);
        add_opt(&mut out.port_xmit_discards, h.port_xmit_discards);
        add_opt(&mut out.port_rcv_errors, h.port_rcv_errors);
        add_opt(
            &mut out.np_ecn_marked_roce_packets,
            h.np_ecn_marked_roce_packets,
        );
        add_opt(&mut out.rp_cnp_handled, h.rp_cnp_handled);
        add_opt(&mut out.np_cnp_sent, h.np_cnp_sent);
        add_opt(&mut out.rp_cnp_ignored, h.rp_cnp_ignored);
        add_opt(&mut out.out_of_sequence, h.out_of_sequence);
        add_opt(&mut out.packet_seq_err, h.packet_seq_err);
        add_opt(&mut out.implied_nak_seq_err, h.implied_nak_seq_err);
        add_opt(&mut out.rnr_nak_retry_err, h.rnr_nak_retry_err);
        add_opt(&mut out.local_ack_timeout_err, h.local_ack_timeout_err);
        add_opt(&mut out.rx_write_requests, h.rx_write_requests);
        add_opt(&mut out.rx_read_requests, h.rx_read_requests);
        add_opt(&mut out.duplicate_request, h.duplicate_request);
        add_opt(&mut out.out_of_buffer, h.out_of_buffer);
        add_opt(&mut out.roce_adp_retrans, h.roce_adp_retrans);
        add_opt(&mut out.roce_adp_retrans_to, h.roce_adp_retrans_to);
        add_opt(&mut out.roce_slow_restart, h.roce_slow_restart);
        add_opt(&mut out.roce_slow_restart_cnps, h.roce_slow_restart_cnps);
        add_opt(&mut out.roce_slow_restart_trans, h.roce_slow_restart_trans);
        add_opt(&mut out.req_cqe_error, h.req_cqe_error);
        add_opt(&mut out.resp_cqe_error, h.resp_cqe_error);
        add_opt(&mut out.pfc_rx_pause_total, h.pfc_rx_pause_total);
        add_opt(&mut out.pfc_tx_pause_total, h.pfc_tx_pause_total);
        for (k, &v) in &h.pfc_counters {
            let entry = out.pfc_counters.entry(k.clone()).or_insert(0);
            *entry = entry.saturating_add(v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn write_file(path: &Path, body: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, body).unwrap();
    }

    #[test]
    fn reads_ib_hw_and_pfc_counters_and_computes_exact_deltas() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        let port = root.join("class/infiniband/mlx5_0/ports/1");
        write_file(&port.join("state"), "4: ACTIVE\n");
        write_file(&port.join("rate"), "400 Gb/sec (4X NDR)\n");
        write_file(&port.join("counters/port_xmit_data"), "1000\n");
        write_file(&port.join("counters/port_rcv_data"), "500\n");
        write_file(&port.join("counters/port_xmit_wait"), "42\n");
        write_file(&port.join("counters/port_rcv_errors"), "not supported\n");
        write_file(&port.join("hw_counters/np_ecn_marked_roce_packets"), "10\n");
        write_file(&port.join("hw_counters/rp_cnp_handled"), "5\n");
        write_file(&port.join("hw_counters/np_cnp_sent"), "3\n");
        write_file(&port.join("hw_counters/out_of_sequence"), "2\n");
        write_file(&port.join("hw_counters/packet_seq_err"), "1\n");
        write_file(&port.join("hw_counters/rnr_nak_retry_err"), "0\n");
        write_file(&port.join("hw_counters/rx_write_requests"), "100\n");
        write_file(&port.join("hw_counters/duplicate_request"), "7\n");
        write_file(&port.join("gid_attrs/ndevs/0"), "enp1s0np0\n");
        write_file(&port.join("gid_attrs/ndevs/1"), "enp1s0np0\n");
        write_file(
            &root.join("class/net/enp1s0np0/statistics/rx_prio3_pause"),
            "100\n",
        );
        write_file(
            &root.join("class/net/enp1s0np0/statistics/tx_prio3_pause"),
            "200\n",
        );
        write_file(
            &root.join("class/net/enp1s0np0/statistics/rx_dropped"),
            "4\n",
        );

        let before = read_port_counters_from(root, "mlx5_0", 1, false).unwrap();
        assert_eq!(before.state.as_deref(), Some("4: ACTIVE"));
        assert_eq!(before.netdevs, vec!["enp1s0np0".to_string()]);
        assert!(!before.counters.contains_key("port_rcv_errors"));

        // Advance counters for after snapshot.
        write_file(&port.join("counters/port_xmit_data"), "3500\n");
        write_file(&port.join("counters/port_rcv_data"), "750\n");
        write_file(&port.join("counters/port_xmit_wait"), "1042\n");
        write_file(&port.join("hw_counters/np_ecn_marked_roce_packets"), "85\n");
        write_file(&port.join("hw_counters/rp_cnp_handled"), "20\n");
        write_file(&port.join("hw_counters/np_cnp_sent"), "9\n");
        write_file(&port.join("hw_counters/out_of_sequence"), "6\n");
        write_file(&port.join("hw_counters/packet_seq_err"), "4\n");
        write_file(&port.join("hw_counters/rnr_nak_retry_err"), "2\n");
        write_file(&port.join("hw_counters/rx_write_requests"), "1124\n");
        write_file(&port.join("hw_counters/duplicate_request"), "10\n");
        write_file(
            &root.join("class/net/enp1s0np0/statistics/rx_prio3_pause"),
            "600\n",
        );
        write_file(
            &root.join("class/net/enp1s0np0/statistics/tx_prio3_pause"),
            "250\n",
        );
        write_file(
            &root.join("class/net/enp1s0np0/statistics/rx_dropped"),
            "4\n",
        );

        let after = read_port_counters_from(root, "mlx5_0", 1, false).unwrap();
        let delta = before.delta(&after).unwrap();

        assert!(delta.reset_counters.is_empty());
        assert_eq!(delta.highlights.port_xmit_data_words, Some(2500));
        assert_eq!(delta.highlights.port_xmit_bytes, Some(10_000));
        assert_eq!(delta.highlights.port_rcv_data_words, Some(250));
        assert_eq!(delta.highlights.port_rcv_bytes, Some(1_000));
        assert_eq!(delta.highlights.port_xmit_wait, Some(1000));
        assert_eq!(delta.highlights.port_rcv_errors, None);
        assert_eq!(delta.highlights.np_ecn_marked_roce_packets, Some(75));
        assert_eq!(delta.highlights.rp_cnp_handled, Some(15));
        assert_eq!(delta.highlights.np_cnp_sent, Some(6));
        assert_eq!(delta.highlights.out_of_sequence, Some(4));
        assert_eq!(delta.highlights.packet_seq_err, Some(3));
        assert_eq!(delta.highlights.rnr_nak_retry_err, Some(2));
        assert_eq!(delta.highlights.rx_write_requests, Some(1024));
        assert_eq!(delta.highlights.duplicate_request, Some(3));
        assert_eq!(delta.highlights.pfc_rx_pause_total, Some(500));
        assert_eq!(delta.highlights.pfc_tx_pause_total, Some(50));
        assert_eq!(delta.pfc_source_mismatch, None);
        assert_eq!(before.pfc_source.as_deref(), Some("sysfs:enp1s0np0"));
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("sysfs:enp1s0np0:rx_prio3_pause"),
            Some(&500)
        );
        assert_eq!(
            delta.netdev_counters.get("enp1s0np0/rx_dropped"),
            Some(&0)
        );
    }

    #[test]
    fn aggregate_sysfs_pause_does_not_suppress_ethtool_per_priority_pfc_fallback() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        let port = root.join("class/infiniband/mlx5_0/ports/1");
        write_file(&port.join("gid_attrs/ndevs/0"), "enp1s0np0\n");
        write_file(
            &root.join("class/net/enp1s0np0/statistics/rx_pause_ctrl_phy"),
            "1000\n",
        );

        let before = read_port_counters_with_fallback(
            root,
            "mlx5_0",
            1,
            Some(|ndev: &str| {
                assert_eq!(ndev, "enp1s0np0");
                let mut m = BTreeMap::new();
                m.insert("pfc/rx_prio3_pause".to_string(), 10);
                m.insert("pfc/tx_prio3_pause".to_string(), 20);
                Ok(m)
            }),
        )
        .unwrap();

        write_file(
            &root.join("class/net/enp1s0np0/statistics/rx_pause_ctrl_phy"),
            "1250\n",
        );
        let after = read_port_counters_with_fallback(
            root,
            "mlx5_0",
            1,
            Some(|_ndev: &str| {
                let mut m = BTreeMap::new();
                m.insert("pfc/rx_prio3_pause".to_string(), 35);
                m.insert("pfc/tx_prio3_pause".to_string(), 28);
                Ok(m)
            }),
        )
        .unwrap();

        assert_eq!(before.pfc_source.as_deref(), Some("ethtool:enp1s0np0"));
        let delta = before.delta(&after).unwrap();
        assert_eq!(delta.pfc_source_mismatch, None);
        // Aggregate sysfs pause stat is retained separately in raw map, NOT mixed into frame totals.
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("sysfs:enp1s0np0:rx_pause_ctrl_phy"),
            Some(&250)
        );
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("ethtool:enp1s0np0:rx_prio3_pause"),
            Some(&25)
        );
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("ethtool:enp1s0np0:tx_prio3_pause"),
            Some(&8)
        );
        assert_eq!(delta.highlights.pfc_rx_pause_total, Some(25));
        assert_eq!(delta.highlights.pfc_tx_pause_total, Some(8));
    }

    #[test]
    fn alias_or_source_failover_cannot_fabricate_pfc_traffic_or_resets() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        let port = root.join("class/infiniband/mlx5_0/ports/1");
        write_file(&port.join("gid_attrs/ndevs/0"), "eth0\n");
        write_file(&port.join("gid_attrs/ndevs/1"), "eth1\n");
        write_file(&root.join("class/net/eth0/statistics/rx_prio3_pause"), "5000\n");
        write_file(&root.join("class/net/eth1/statistics/rx_prio3_pause"), "12\n");

        // Snapshot 1 selects eth0 (first alias with per-priority PFC).
        let before = read_port_counters_from(root, "mlx5_0", 1, false).unwrap();
        assert_eq!(before.pfc_source.as_deref(), Some("sysfs:eth0"));

        // Snapshot 2: eth0's sysfs file becomes unreadable/absent, so eth1 supplies PFC instead.
        fs::remove_file(root.join("class/net/eth0/statistics/rx_prio3_pause")).unwrap();
        let after = read_port_counters_from(root, "mlx5_0", 1, false).unwrap();
        assert_eq!(after.pfc_source.as_deref(), Some("sysfs:eth1"));

        let delta = before.delta(&after).unwrap();
        assert!(
            delta.reset_counters.is_empty(),
            "alias failover must not fabricate counter reset: {:?}",
            delta.reset_counters
        );
        assert_eq!(delta.highlights.pfc_rx_pause_total, None);
        assert_eq!(delta.highlights.pfc_tx_pause_total, None);
        assert_eq!(
            delta.pfc_source_mismatch.as_deref(),
            Some("sysfs:eth0 -> sysfs:eth1")
        );

        // Also check sysfs -> ethtool source change on the same netdev cannot subtract across sources.
        let after_ethtool = read_port_counters_with_fallback(
            root,
            "mlx5_0",
            1,
            Some(|ndev: &str| {
                if ndev == "eth0" {
                    let mut m = BTreeMap::new();
                    m.insert("pfc/rx_prio3_pause".to_string(), 9999);
                    Ok(m)
                } else {
                    Ok(BTreeMap::new())
                }
            }),
        )
        .unwrap();
        assert_eq!(after_ethtool.pfc_source.as_deref(), Some("ethtool:eth0"));
        let delta_src = before.delta(&after_ethtool).unwrap();
        assert!(delta_src.reset_counters.is_empty());
        assert_eq!(delta_src.highlights.pfc_rx_pause_total, None);
        assert_eq!(
            delta_src.pfc_source_mismatch.as_deref(),
            Some("sysfs:eth0 -> ethtool:eth0")
        );
    }

    #[test]
    fn pfc_frame_totals_exclude_duration_transition_octets_and_aggregate_stats() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        let port = root.join("class/infiniband/mlx5_0/ports/1");
        write_file(&port.join("gid_attrs/ndevs/0"), "enp1s0np0\n");
        let stats = root.join("class/net/enp1s0np0/statistics");
        write_file(&stats.join("rx_prio3_pause"), "100\n");
        write_file(&stats.join("rx_prio4_pause"), "50\n");
        write_file(&stats.join("rx_prio3_pause_duration"), "10000\n");
        write_file(&stats.join("rx_prio3_pause_transition"), "500\n");
        write_file(&stats.join("rx_prio3_pause_octets"), "20000\n");
        write_file(&stats.join("rx_pause_ctrl_phy"), "300\n");
        write_file(&stats.join("tx_prio3_pause"), "40\n");
        write_file(&stats.join("tx_prio3_pause_duration"), "8000\n");

        let before = read_port_counters_from(root, "mlx5_0", 1, false).unwrap();

        write_file(&stats.join("rx_prio3_pause"), "112\n");
        write_file(&stats.join("rx_prio4_pause"), "53\n");
        write_file(&stats.join("rx_prio3_pause_duration"), "99000\n");
        write_file(&stats.join("rx_prio3_pause_transition"), "550\n");
        write_file(&stats.join("rx_prio3_pause_octets"), "29000\n");
        write_file(&stats.join("rx_pause_ctrl_phy"), "400\n");
        write_file(&stats.join("tx_prio3_pause"), "47\n");
        write_file(&stats.join("tx_prio3_pause_duration"), "18000\n");

        let after = read_port_counters_from(root, "mlx5_0", 1, false).unwrap();
        let delta = before.delta(&after).unwrap();

        // Only rx_prio3_pause (+12) + rx_prio4_pause (+3) = 15; tx_prio3_pause (+7) = 7.
        assert_eq!(delta.highlights.pfc_rx_pause_total, Some(15));
        assert_eq!(delta.highlights.pfc_tx_pause_total, Some(7));
        // Raw map still preserves duration/transition/octets/aggregate pause stats!
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("sysfs:enp1s0np0:rx_prio3_pause_duration"),
            Some(&89_000)
        );
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("sysfs:enp1s0np0:rx_prio3_pause_transition"),
            Some(&50)
        );
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("sysfs:enp1s0np0:rx_prio3_pause_octets"),
            Some(&9_000)
        );
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("sysfs:enp1s0np0:tx_prio3_pause_duration"),
            Some(&10_000)
        );
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("sysfs:enp1s0np0:rx_pause_ctrl_phy"),
            Some(&100)
        );
    }

    #[test]
    fn handles_absent_counters_resets_and_port_mismatch_cleanly() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        let port = root.join("class/infiniband/mlx5_1/ports/1");
        write_file(&port.join("counters/port_xmit_data"), "500\n");
        write_file(&port.join("hw_counters/out_of_sequence"), "20\n");

        let before = read_port_counters_from(root, "mlx5_1", 1, false).unwrap();
        // Simulate counter reset on `out_of_sequence` (20 -> 5).
        write_file(&port.join("counters/port_xmit_data"), "900\n");
        write_file(&port.join("hw_counters/out_of_sequence"), "5\n");
        let after = read_port_counters_from(root, "mlx5_1", 1, false).unwrap();

        let delta = before.delta(&after).unwrap();
        assert_eq!(delta.highlights.port_xmit_bytes, Some(1600));
        assert_eq!(delta.highlights.out_of_sequence, None);
        assert_eq!(delta.highlights.pfc_rx_pause_total, None);
        assert_eq!(delta.reset_counters, vec!["hw_counters/out_of_sequence"]);

        let mut other = after.clone();
        other.port = 2;
        assert!(matches!(
            before.delta(&other),
            Err(CounterError::PortMismatch { .. })
        ));
        assert!(matches!(
            read_port_counters_from(root, "../bad", 1, false),
            Err(CounterError::InvalidDevice { .. })
        ));
        assert!(matches!(
            read_port_counters_from(root, "mlx5_missing", 1, false),
            Err(CounterError::PortNotFound { .. })
        ));
    }

    #[test]
    fn aggregates_highlights_without_fabricating_missing_fields() {
        let a = G0CounterHighlights {
            port_xmit_bytes: Some(1000),
            out_of_sequence: Some(2),
            pfc_rx_pause_total: Some(10),
            ..Default::default()
        };
        let b = G0CounterHighlights {
            port_xmit_bytes: Some(2500),
            out_of_sequence: Some(3),
            pfc_rx_pause_total: None,
            ..Default::default()
        };
        let agg = aggregate_highlights([&a, &b]);
        assert_eq!(agg.port_xmit_bytes, Some(3500));
        assert_eq!(agg.out_of_sequence, Some(5));
        assert_eq!(agg.pfc_rx_pause_total, Some(10));
        assert_eq!(agg.np_ecn_marked_roce_packets, None);
    }

    #[test]
    fn partial_sysfs_pfc_supplements_missing_keys_from_ethtool_without_double_counting() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        let port = root.join("class/infiniband/mlx5_0/ports/1");
        write_file(&port.join("gid_attrs/ndevs/0"), "enp1s0np0\n");

        // Sysfs exposes ONLY rx_prio3_pause (incomplete coverage: missing tx and other priorities).
        let stats = root.join("class/net/enp1s0np0/statistics");
        write_file(&stats.join("rx_prio3_pause"), "100\n");

        let before = read_port_counters_with_fallback(
            root,
            "mlx5_0",
            1,
            Some(|ndev: &str| {
                assert_eq!(ndev, "enp1s0np0");
                let mut m = BTreeMap::new();
                // Overlaps sysfs rx_prio3_pause (must be ignored to prevent double-counting!)
                m.insert("pfc/rx_prio3_pause".to_string(), 900);
                // Missing in sysfs (must be supplemented from ethtool!)
                m.insert("pfc/tx_prio3_pause".to_string(), 200);
                m.insert("pfc/rx_prio4_pause".to_string(), 10);
                Ok(m)
            }),
        )
        .unwrap();
        assert_eq!(before.pfc_source.as_deref(), Some("mixed:enp1s0np0"));
        assert!(before
            .netdev_counters
            .contains_key("sysfs:enp1s0np0:rx_prio3_pause"));
        assert!(
            !before
                .netdev_counters
                .contains_key("ethtool:enp1s0np0:rx_prio3_pause"),
            "existing sysfs key must never also be ingested from ethtool"
        );
        assert!(before
            .netdev_counters
            .contains_key("ethtool:enp1s0np0:tx_prio3_pause"));
        assert!(before
            .netdev_counters
            .contains_key("ethtool:enp1s0np0:rx_prio4_pause"));

        // Advance counters in both sysfs and ethtool (with huge bogus jump on overlapping ethtool rx_prio3_pause).
        write_file(&stats.join("rx_prio3_pause"), "140\n");
        let after = read_port_counters_with_fallback(
            root,
            "mlx5_0",
            1,
            Some(|_ndev: &str| {
                let mut m = BTreeMap::new();
                m.insert("pfc/rx_prio3_pause".to_string(), 99_999);
                m.insert("pfc/tx_prio3_pause".to_string(), 215);
                m.insert("pfc/rx_prio4_pause".to_string(), 13);
                Ok(m)
            }),
        )
        .unwrap();
        assert_eq!(after.pfc_source.as_deref(), Some("mixed:enp1s0np0"));

        let delta = before.delta(&after).unwrap();
        assert_eq!(delta.pfc_source_mismatch, None);
        assert!(delta.reset_counters.is_empty());
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("sysfs:enp1s0np0:rx_prio3_pause"),
            Some(&40)
        );
        assert!(!delta
            .highlights
            .pfc_counters
            .contains_key("ethtool:enp1s0np0:rx_prio3_pause"));
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("ethtool:enp1s0np0:tx_prio3_pause"),
            Some(&15)
        );
        assert_eq!(
            delta
                .highlights
                .pfc_counters
                .get("ethtool:enp1s0np0:rx_prio4_pause"),
            Some(&3)
        );
        // RX total = 40 (sysfs rx_prio3) + 3 (ethtool rx_prio4) = 43 (zero double-count of rx_prio3!).
        assert_eq!(delta.highlights.pfc_rx_pause_total, Some(43));
        assert_eq!(delta.highlights.pfc_tx_pause_total, Some(15));

        // If individual keys flip between sysfs and ethtool while both snapshots remain mixed:<ndev>,
        // delta() must flag pfc_source_mismatch and never subtract across sources.
        fs::remove_file(stats.join("rx_prio3_pause")).unwrap();
        write_file(&stats.join("tx_prio3_pause"), "5\n");
        let after_flipped = read_port_counters_with_fallback(
            root,
            "mlx5_0",
            1,
            Some(|_ndev: &str| {
                let mut m = BTreeMap::new();
                m.insert("pfc/rx_prio3_pause".to_string(), 5);
                m.insert("pfc/tx_prio3_pause".to_string(), 220);
                Ok(m)
            }),
        )
        .unwrap();
        assert_eq!(after_flipped.pfc_source.as_deref(), Some("mixed:enp1s0np0"));
        let delta_flipped = before.delta(&after_flipped).unwrap();
        assert!(delta_flipped.reset_counters.is_empty());
        assert_eq!(delta_flipped.highlights.pfc_rx_pause_total, None);
        assert_eq!(delta_flipped.highlights.pfc_tx_pause_total, None);
        let mismatch = delta_flipped
            .pfc_source_mismatch
            .as_deref()
            .expect("expected per-key source flip mismatch");
        assert!(mismatch.contains("rx_prio3_pause: sysfs:enp1s0np0 -> ethtool:enp1s0np0"));
        assert!(mismatch.contains("tx_prio3_pause: ethtool:enp1s0np0 -> sysfs:enp1s0np0"));

        // When sysfs provides all 16 canonical rx/tx prio0..7 counters, ethtool is not invoked.
        for prio in 0..8 {
            write_file(&stats.join(format!("rx_prio{prio}_pause")), "10\n");
            write_file(&stats.join(format!("tx_prio{prio}_pause")), "20\n");
        }
        let full_sysfs = read_port_counters_with_fallback(
            root,
            "mlx5_0",
            1,
            Some(|_ndev: &str| -> Result<BTreeMap<String, u64>, String> {
                panic!("ethtool fallback must not run when sysfs covers all 16 PFC counters");
            }),
        )
        .unwrap();
        assert_eq!(full_sysfs.pfc_source.as_deref(), Some("sysfs:enp1s0np0"));
    }
}
