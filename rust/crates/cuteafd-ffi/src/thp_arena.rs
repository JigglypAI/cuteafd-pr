//! Strict 2 MiB Transparent Huge Page (THP) anonymous host arena allocator (RFC #425 R2 §2, B4, I4).
//!
//! Contracts enforced:
//! - Strictly 2 MiB-aligned size and virtual base address (`PROT_NONE` guard pages on both sides
//!   isolate the arena VMA in `/proc/self/smaps`).
//! - Uses `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` + `mprotect(PROT_READ | PROT_WRITE)` +
//!   `madvise(MADV_HUGEPAGE)` + base-page fault-in + `madvise(MADV_COLLAPSE)` + explicit
//!   `/proc/self/smaps` verification (`Rss == size` and `AnonHugePages == size`, no `nh` flag).
//! - **No 4 KiB fallback**: if 2 MiB THP is unavailable, disabled, or fails verification,
//!   allocation refuses cleanly with a typed error and `munmap`s immediately (zero leaks).
//! - **Zero `mlock` and zero `memory.low`**: pinning happens exclusively via RDMA `ibv_reg_mr`,
//!   with `RLIMIT_MEMLOCK` verified upfront.
//! - Named `memory_ledger` accounting under `Space::Pinned`, device `-1` (`remote-arena/kv` or
//!   `remote-arena/engram`), retired automatically on drop/abort.

use crate::memory_ledger::{self, Space, Tag};
use cuteafd_core::remote_arena::{
    registration_overhead_bytes, RemoteArenaOwner, RemoteArenaRefusal, REMOTE_ARENA_THP_BYTES,
};
use std::ffi::c_void;
use std::fs;
use std::io;
use std::ptr::NonNull;
use thiserror::Error;

/// Linux UAPI `MADV_COLLAPSE` (Linux 6.1+): synchronously collapse anonymous pages into 2 MiB PMDs.
const MADV_COLLAPSE: libc::c_int = 25;

/// Typed errors from the strict 2 MiB THP host arena allocator.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ThpArenaError {
    #[error("arena size {bytes} must be nonzero and a multiple of 2 MiB ({REMOTE_ARENA_THP_BYTES})")]
    InvalidSize { bytes: usize },
    #[error("host base page size {page_bytes} is invalid for 2 MiB THP")]
    InvalidBasePageSize { page_bytes: usize },
    #[error("2 MiB THP unavailable on host: {detail}")]
    ThpUnavailable { detail: String },
    #[error("Linux memory admission data missing or invalid: {detail}")]
    AdmissionDataMissing { detail: String },
    #[error(
        "insufficient measured memory headroom: required {required_bytes} B, admissible {admissible_bytes} B (overcommit={overcommit_mode}, commit_available={commit_available_bytes} B)"
    )]
    InsufficientHeadroom {
        required_bytes: u64,
        admissible_bytes: u64,
        overcommit_mode: i32,
        commit_available_bytes: u64,
    },
    #[error("RLIMIT_MEMLOCK ({limit_bytes} B) below requested arena ({requested_bytes} B)")]
    MemlockInsufficient {
        limit_bytes: u64,
        requested_bytes: u64,
    },
    #[error("system call `{op}` failed: {detail}")]
    SyscallFailed { op: &'static str, detail: String },
    #[error("2 MiB THP smaps verification failed (no 4 KiB fallback): {detail}")]
    SmapsVerificationFailed { detail: String },
}

impl ThpArenaError {
    pub fn to_refusal(&self) -> RemoteArenaRefusal {
        match self {
            Self::InvalidSize { bytes } => RemoteArenaRefusal::InvalidSize { bytes: *bytes },
            Self::InvalidBasePageSize { page_bytes } => RemoteArenaRefusal::ThpUnavailable {
                detail: format!("invalid base page size {page_bytes}"),
            },
            Self::ThpUnavailable { detail } | Self::AdmissionDataMissing { detail } => {
                RemoteArenaRefusal::ThpUnavailable {
                    detail: detail.clone(),
                }
            }
            Self::InsufficientHeadroom {
                required_bytes,
                admissible_bytes,
                ..
            } => RemoteArenaRefusal::InsufficientHeadroom {
                required_bytes: *required_bytes,
                admissible_bytes: *admissible_bytes,
            },
            Self::MemlockInsufficient {
                limit_bytes,
                requested_bytes,
            } => RemoteArenaRefusal::MemlockInsufficient {
                limit_bytes: *limit_bytes,
                requested_bytes: *requested_bytes,
            },
            Self::SyscallFailed { op, detail } => RemoteArenaRefusal::ThpUnavailable {
                detail: format!("{op}: {detail}"),
            },
            Self::SmapsVerificationFailed { detail } => RemoteArenaRefusal::ThpVerificationFailed {
                detail: detail.clone(),
            },
        }
    }
}

/// Measured admission breakdown computed from `/proc/meminfo`, `/proc/zoneinfo`,
/// `/proc/sys/vm/overcommit_memory`, and `RLIMIT_MEMLOCK` (mirrors R2 `memory.hpp:99-186`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThpAdmissionReport {
    pub arena_bytes: u64,
    pub base_page_bytes: u64,
    pub mem_available_bytes: u64,
    pub mem_free_plus_inactive_file_bytes: u64,
    pub admissible_bytes: u64,
    pub zone_high_low_bytes: u64,
    pub page_metadata_bytes: u64,
    pub collapse_scratch_bytes: u64,
    pub required_bytes: u64,
    pub overcommit_mode: i32,
    pub commit_available_bytes: u64,
    pub registration_estimate_bytes: u64,
}

/// Verified `/proc/self/smaps` summary for the isolated arena VMA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmapsVmaCheck {
    pub rss_kib: u64,
    pub anon_huge_kib: u64,
    pub kernel_page_kib: u64,
    pub mmu_page_kib: u64,
    pub nohuge_flag: bool,
}

/// System probe interface, injectable for deterministic CPU refusal tests.
pub trait ThpSystem {
    fn base_page_size(&self) -> Result<usize, ThpArenaError>;
    fn read_thp_enabled(&self) -> Result<String, ThpArenaError>;
    fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError>;
    fn read_meminfo(&self) -> Result<String, ThpArenaError>;
    fn read_zoneinfo(&self) -> Result<String, ThpArenaError>;
    fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError>;
    /// Returns `None` for `RLIM_INFINITY`, or `Some(limit_bytes)`.
    fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError>;
    fn read_self_smaps(&self) -> Result<String, ThpArenaError>;
    /// Reads `/proc/self/smaps` text to certify the isolated VMA `[start, start + bytes)`.
    /// Defaults to [`Self::read_self_smaps`].
    fn read_self_smaps_for(&self, _start: usize, _bytes: usize) -> Result<String, ThpArenaError> {
        self.read_self_smaps()
    }
    /// Synchronously collapses anonymous pages in `[ptr, ptr + bytes)` into 2 MiB PMDs
    /// (`madvise(MADV_COLLAPSE)`). Returns `Ok(())` on `EINVAL` (pre-6.1 kernel) so the
    /// subsequent `/proc/self/smaps` check remains the strict 100% `AnonHugePages` gate.
    ///
    /// # Safety
    /// `[ptr, ptr + bytes)` must be a live, 2 MiB-aligned RW anonymous mapping owned by caller.
    unsafe fn collapse_huge_pages(&self, ptr: *mut c_void, bytes: usize)
        -> Result<(), ThpArenaError>;
}

/// Real Linux procfs/sysfs/rlimit system probe.
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxThpSystem;

impl ThpSystem for LinuxThpSystem {
    fn base_page_size(&self) -> Result<usize, ThpArenaError> {
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if size <= 0 {
            return Err(ThpArenaError::InvalidBasePageSize { page_bytes: 0 });
        }
        Ok(size as usize)
    }

    fn read_thp_enabled(&self) -> Result<String, ThpArenaError> {
        fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").map_err(|e| {
            ThpArenaError::ThpUnavailable {
                detail: format!("cannot read /sys/kernel/mm/transparent_hugepage/enabled: {e}"),
            }
        })
    }

    fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> {
        let raw =
            fs::read_to_string("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size").map_err(
                |e| ThpArenaError::ThpUnavailable {
                    detail: format!(
                        "cannot read /sys/kernel/mm/transparent_hugepage/hpage_pmd_size: {e}"
                    ),
                },
            )?;
        raw.trim().parse::<u64>().map_err(|e| ThpArenaError::ThpUnavailable {
            detail: format!("invalid hpage_pmd_size `{}`: {e}", raw.trim()),
        })
    }

    fn read_meminfo(&self) -> Result<String, ThpArenaError> {
        fs::read_to_string("/proc/meminfo").map_err(|e| ThpArenaError::AdmissionDataMissing {
            detail: format!("cannot read /proc/meminfo: {e}"),
        })
    }

    fn read_zoneinfo(&self) -> Result<String, ThpArenaError> {
        fs::read_to_string("/proc/zoneinfo").map_err(|e| ThpArenaError::AdmissionDataMissing {
            detail: format!("cannot read /proc/zoneinfo: {e}"),
        })
    }

    fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> {
        let raw = fs::read_to_string("/proc/sys/vm/overcommit_memory").map_err(|e| {
            ThpArenaError::AdmissionDataMissing {
                detail: format!("cannot read /proc/sys/vm/overcommit_memory: {e}"),
            }
        })?;
        raw.trim()
            .parse::<i32>()
            .map_err(|e| ThpArenaError::AdmissionDataMissing {
                detail: format!("invalid /proc/sys/vm/overcommit_memory `{}`: {e}", raw.trim()),
            })
    }

    fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `limit` is a valid writable `libc::rlimit`.
        let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) };
        if rc != 0 {
            return Err(ThpArenaError::SyscallFailed {
                op: "getrlimit(RLIMIT_MEMLOCK)",
                detail: io::Error::last_os_error().to_string(),
            });
        }
        if limit.rlim_cur == libc::RLIM_INFINITY {
            Ok(None)
        } else {
            Ok(Some(limit.rlim_cur))
        }
    }

    fn read_self_smaps(&self) -> Result<String, ThpArenaError> {
        fs::read_to_string("/proc/self/smaps").map_err(|e| ThpArenaError::SmapsVerificationFailed {
            detail: format!("cannot read /proc/self/smaps: {e}"),
        })
    }

    unsafe fn collapse_huge_pages(
        &self,
        ptr: *mut c_void,
        bytes: usize,
    ) -> Result<(), ThpArenaError> {
        // Retry briefly only on transient EAGAIN; ENOMEM or other errors fail closed immediately
        // (no 4 KiB fallback).
        for attempt in 0..3 {
            // SAFETY: caller guarantees `[ptr, ptr + bytes)` is a live 2 MiB-aligned RW VMA.
            if unsafe { libc::madvise(ptr, bytes, MADV_COLLAPSE) } == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::EINVAL) => return Ok(()),
                Some(libc::EAGAIN) if attempt < 2 => {
                    std::thread::yield_now();
                    continue;
                }
                _ => {
                    return Err(ThpArenaError::SyscallFailed {
                        op: "madvise(MADV_COLLAPSE)",
                        detail: err.to_string(),
                    });
                }
            }
        }
        unreachable!()
    }
}

/// Validates `/sys/kernel/mm/transparent_hugepage/enabled` text.
/// Accepts `[always]` or `[madvise]`; refuses `[never]` or malformed text.
pub fn verify_thp_enabled_mode(enabled_text: &str) -> Result<(), ThpArenaError> {
    let active = enabled_text
        .split_whitespace()
        .find(|tok| tok.starts_with('[') && tok.ends_with(']'));
    match active {
        Some("[always]") | Some("[madvise]") => Ok(()),
        Some(other) => Err(ThpArenaError::ThpUnavailable {
            detail: format!("transparent_hugepage/enabled mode is {other}; 2 MiB THP requires [always] or [madvise]"),
        }),
        None => Err(ThpArenaError::ThpUnavailable {
            detail: format!("cannot parse transparent_hugepage/enabled: `{}`", enabled_text.trim()),
        }),
    }
}

/// Parses `/proc/zoneinfo` low/high watermarks across all memory zones (R2 `memory.hpp:101-123`).
pub fn parse_zoneinfo_watermark_pages(zoneinfo: &str) -> Result<u64, ThpArenaError> {
    let mut total = 0u64;
    let mut low = 0u64;
    let mut waiting_high = false;
    let mut found_any = false;

    for line in zoneinfo.lines() {
        let mut parts = line.split_whitespace();
        let Some(name) = parts.next() else {
            continue;
        };
        if name != "low" && name != "high" {
            continue;
        }
        let Some(val_str) = parts.next() else {
            return Err(ThpArenaError::AdmissionDataMissing {
                detail: format!("missing value for zoneinfo `{name}`"),
            });
        };
        let value = val_str
            .parse::<u64>()
            .map_err(|e| ThpArenaError::AdmissionDataMissing {
                detail: format!("invalid zoneinfo `{name}` value `{val_str}`: {e}"),
            })?;
        if name == "low" && !waiting_high {
            waiting_high = true;
            low = value;
        } else if name == "high" && waiting_high && value >= low {
            total = total.saturating_add(value - low);
            waiting_high = false;
            found_any = true;
        } else {
            return Err(ThpArenaError::AdmissionDataMissing {
                detail: "inconsistent /proc/zoneinfo low/high watermark ordering".into(),
            });
        }
    }

    if !found_any || waiting_high {
        return Err(ThpArenaError::AdmissionDataMissing {
            detail: "incomplete /proc/zoneinfo watermarks".into(),
        });
    }
    Ok(total)
}

#[derive(Debug, Default)]
struct MeminfoFields {
    mem_available_kib: Option<u64>,
    mem_free_kib: Option<u64>,
    inactive_file_kib: Option<u64>,
    commit_limit_kib: Option<u64>,
    committed_as_kib: Option<u64>,
}

fn parse_meminfo(meminfo: &str) -> Result<MeminfoFields, ThpArenaError> {
    let mut out = MeminfoFields::default();
    for line in meminfo.lines() {
        let mut parts = line.split_whitespace();
        let (Some(key), Some(val_str), Some(unit)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if unit != "kB" {
            continue;
        }
        let Ok(value) = val_str.parse::<u64>() else {
            continue;
        };
        match key {
            "MemAvailable:" => out.mem_available_kib = Some(value),
            "MemFree:" => out.mem_free_kib = Some(value),
            "Inactive(file):" => out.inactive_file_kib = Some(value),
            "CommitLimit:" => out.commit_limit_kib = Some(value),
            "Committed_AS:" => out.committed_as_kib = Some(value),
            _ => {}
        }
    }
    if out.mem_available_kib.is_none()
        || out.mem_free_kib.is_none()
        || out.inactive_file_kib.is_none()
        || out.commit_limit_kib.is_none()
        || out.committed_as_kib.is_none()
    {
        return Err(ThpArenaError::AdmissionDataMissing {
            detail: "missing required fields in /proc/meminfo".into(),
        });
    }
    Ok(out)
}

/// Checks THP availability, R2 memory/zoneinfo/overcommit headroom, and `RLIMIT_MEMLOCK`
/// without mapping any memory.
pub fn check_thp_admission(
    bytes: usize,
    sys: &dyn ThpSystem,
) -> Result<ThpAdmissionReport, ThpArenaError> {
    if bytes == 0 || bytes % REMOTE_ARENA_THP_BYTES != 0 {
        return Err(ThpArenaError::InvalidSize { bytes });
    }
    let base_page = sys.base_page_size()?;
    if base_page == 0 || !base_page.is_power_of_two() || base_page > REMOTE_ARENA_THP_BYTES {
        return Err(ThpArenaError::InvalidBasePageSize {
            page_bytes: base_page,
        });
    }

    let enabled = sys.read_thp_enabled()?;
    verify_thp_enabled_mode(&enabled)?;
    let pmd_size = sys.read_hpage_pmd_size()?;
    if pmd_size != REMOTE_ARENA_THP_BYTES as u64 {
        return Err(ThpArenaError::ThpUnavailable {
            detail: format!(
                "host hpage_pmd_size is {pmd_size} B, required 2 MiB ({REMOTE_ARENA_THP_BYTES} B)"
            ),
        });
    }

    let mem = parse_meminfo(&sys.read_meminfo()?)?;
    let overcommit = sys.read_overcommit_memory()?;
    if !(0..=2).contains(&overcommit) {
        return Err(ThpArenaError::AdmissionDataMissing {
            detail: format!("invalid overcommit_memory={overcommit}"),
        });
    }
    let watermark_pages = parse_zoneinfo_watermark_pages(&sys.read_zoneinfo()?)?;

    let arena_u64 = bytes as u64;
    let base_u64 = base_page as u64;
    let mem_available_bytes = mem.mem_available_kib.unwrap().saturating_mul(1024);
    let mem_free_plus_inactive_file_bytes = mem
        .mem_free_kib
        .unwrap()
        .saturating_add(mem.inactive_file_kib.unwrap())
        .saturating_mul(1024);
    let admissible_bytes = mem_available_bytes.min(mem_free_plus_inactive_file_bytes);
    let zone_high_low_bytes = watermark_pages.saturating_mul(base_u64);
    // R2 memory.hpp:153: one PTE (8 B) + one pin descriptor (8 B) per base page.
    let page_metadata_bytes = (arena_u64 / base_u64).saturating_mul(16);
    let collapse_scratch_bytes = REMOTE_ARENA_THP_BYTES as u64;
    let required_bytes = arena_u64
        .saturating_add(zone_high_low_bytes)
        .saturating_add(page_metadata_bytes)
        .saturating_add(collapse_scratch_bytes);

    let commit_limit = mem.commit_limit_kib.unwrap();
    let committed_as = mem.committed_as_kib.unwrap();
    let commit_available_bytes = commit_limit.saturating_sub(committed_as).saturating_mul(1024);
    let commit_ok = overcommit != 2 || commit_available_bytes >= arena_u64;

    if admissible_bytes < required_bytes || !commit_ok {
        return Err(ThpArenaError::InsufficientHeadroom {
            required_bytes,
            admissible_bytes,
            overcommit_mode: overcommit,
            commit_available_bytes,
        });
    }

    if let Some(limit_bytes) = sys.memlock_limit_bytes()? {
        if limit_bytes < arena_u64 {
            return Err(ThpArenaError::MemlockInsufficient {
                limit_bytes,
                requested_bytes: arena_u64,
            });
        }
    }

    let registration_estimate_bytes =
        registration_overhead_bytes(arena_u64, base_u64, REMOTE_ARENA_THP_BYTES as u64).map_err(
            |e| ThpArenaError::ThpUnavailable {
                detail: e.to_string(),
            },
        )?;

    Ok(ThpAdmissionReport {
        arena_bytes: arena_u64,
        base_page_bytes: base_u64,
        mem_available_bytes,
        mem_free_plus_inactive_file_bytes,
        admissible_bytes,
        zone_high_low_bytes,
        page_metadata_bytes,
        collapse_scratch_bytes,
        required_bytes,
        overcommit_mode: overcommit,
        commit_available_bytes,
        registration_estimate_bytes,
    })
}

/// Parses `/proc/self/smaps` and certifies that the isolated VMA `[start, start + bytes)` is
/// 100% resident and 100% backed by 2 MiB transparent huge pages (`AnonHugePages == bytes/1024`,
/// `Rss == bytes/1024`, no `nh` VmFlag). Rejects partial THP or 4 KiB fallback.
pub fn verify_smaps_thp(
    smaps: &str,
    start: usize,
    bytes: usize,
) -> Result<SmapsVmaCheck, ThpArenaError> {
    if bytes == 0 || bytes % REMOTE_ARENA_THP_BYTES != 0 {
        return Err(ThpArenaError::InvalidSize { bytes });
    }
    let expected_kib = (bytes / 1024) as u64;
    let mut found = false;
    let mut rss_kib = 0u64;
    let mut anon_huge_kib = 0u64;
    let mut kernel_page_kib = 0u64;
    let mut mmu_page_kib = 0u64;
    let mut nohuge_flag = false;

    for line in smaps.lines() {
        if let Some((first, last)) = parse_smaps_header_range(line) {
            if found {
                break;
            }
            if first == start && last.saturating_sub(first) == bytes {
                found = true;
            }
            continue;
        }
        if !found {
            continue;
        }
        if let Some(v) = parse_smaps_kib_field(line, "Rss:") {
            rss_kib = v;
        } else if let Some(v) = parse_smaps_kib_field(line, "AnonHugePages:") {
            anon_huge_kib = v;
        } else if let Some(v) = parse_smaps_kib_field(line, "KernelPageSize:") {
            kernel_page_kib = v;
        } else if let Some(v) = parse_smaps_kib_field(line, "MMUPageSize:") {
            mmu_page_kib = v;
        } else if let Some(rest) = line.strip_prefix("VmFlags:") {
            if rest.split_whitespace().any(|flag| flag == "nh") {
                nohuge_flag = true;
            }
        }
    }

    if !found {
        return Err(ThpArenaError::SmapsVerificationFailed {
            detail: format!(
                "isolated VMA [{start:#x}, {:#x}) ({bytes} B) not found in /proc/self/smaps",
                start + bytes
            ),
        });
    }
    if nohuge_flag || rss_kib != expected_kib || anon_huge_kib != expected_kib {
        return Err(ThpArenaError::SmapsVerificationFailed {
            detail: format!(
                "VMA [{start:#x}, +{bytes}) is not 100% 2 MiB THP backed: expected_kib={expected_kib}, rss_kib={rss_kib}, anon_huge_kib={anon_huge_kib}, kernel_page_kib={kernel_page_kib}, mmu_page_kib={mmu_page_kib}, nohuge={nohuge_flag}"
            ),
        });
    }
    Ok(SmapsVmaCheck {
        rss_kib,
        anon_huge_kib,
        kernel_page_kib,
        mmu_page_kib,
        nohuge_flag,
    })
}

fn parse_smaps_header_range(line: &str) -> Option<(usize, usize)> {
    let range = line.split_whitespace().next()?;
    let (start_hex, end_hex) = range.split_once('-')?;
    let start = usize::from_str_radix(start_hex, 16).ok()?;
    let end = usize::from_str_radix(end_hex, 16).ok()?;
    Some((start, end))
}

fn parse_smaps_kib_field(line: &str, key: &str) -> Option<u64> {
    let rest = line.strip_prefix(key)?;
    let mut parts = rest.split_whitespace();
    let val = parts.next()?.parse::<u64>().ok()?;
    if parts.next()? != "kB" {
        return None;
    }
    Some(val)
}

/// RAII guard for the raw `mmap` reservation while setting up `mprotect`/`madvise`/`smaps`.
struct RawMmapGuard {
    reservation: NonNull<c_void>,
    reservation_bytes: usize,
    armed: bool,
}

impl RawMmapGuard {
    fn disarm(mut self) -> (NonNull<c_void>, usize) {
        self.armed = false;
        (self.reservation, self.reservation_bytes)
    }
}

impl Drop for RawMmapGuard {
    fn drop(&mut self) {
        if self.armed {
            // SAFETY: `reservation` was returned by `mmap(reservation_bytes)` and not yet unmapped.
            let rc = unsafe { libc::munmap(self.reservation.as_ptr(), self.reservation_bytes) };
            if rc != 0 {
                tracing::error!(
                    error = %io::Error::last_os_error(),
                    bytes = self.reservation_bytes,
                    "munmap failed during THP arena rollback"
                );
            }
        }
    }
}

/// Strictly 2 MiB THP-backed, guard-isolated anonymous host arena recorded in `memory_ledger`
/// under `Space::Pinned` with an explicit owner tag (`remote-arena/kv` or `remote-arena/engram`).
pub struct ThpHostArena {
    reservation: NonNull<c_void>,
    reservation_bytes: usize,
    data: NonNull<u8>,
    bytes: usize,
    tag: Tag,
    admission: ThpAdmissionReport,
    smaps: SmapsVmaCheck,
}

// SAFETY: `ThpHostArena` owns its anonymous `mmap` region exclusively; no thread-local state
// is tied to the mapping, so moving ownership across threads is sound.
unsafe impl Send for ThpHostArena {}

impl ThpHostArena {
    /// Allocates a strict 2 MiB THP host arena for `owner` (`remote-arena/kv` or
    /// `remote-arena/engram`) on the current Linux host.
    #[track_caller]
    pub fn allocate(owner: RemoteArenaOwner, bytes: usize) -> Result<Self, ThpArenaError> {
        Self::allocate_with_system(owner.tag(), bytes, &LinuxThpSystem)
    }

    /// Allocates a strict 2 MiB THP host arena with an explicit `memory_ledger::Tag` and
    /// injectable [`ThpSystem`] probe.
    #[track_caller]
    pub fn allocate_with_system(
        tag: Tag,
        bytes: usize,
        sys: &dyn ThpSystem,
    ) -> Result<Self, ThpArenaError> {
        let admission = check_thp_admission(bytes, sys)?;
        let base_page = admission.base_page_bytes as usize;
        let huge = REMOTE_ARENA_THP_BYTES;

        // Reserve `bytes + 2 * 2 MiB` PROT_NONE so we can place a 2 MiB-aligned RW VMA strictly
        // inside with at least one PROT_NONE guard page before and after (isolating the VMA in smaps).
        let reservation_bytes = bytes
            .checked_add(huge.checked_mul(2).ok_or(ThpArenaError::InvalidSize { bytes })?)
            .ok_or(ThpArenaError::InvalidSize { bytes })?;

        // SAFETY: anonymous private reservation with PROT_NONE has no aliasing pointers.
        let raw_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                reservation_bytes,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw_ptr == libc::MAP_FAILED || raw_ptr.is_null() {
            return Err(ThpArenaError::SyscallFailed {
                op: "mmap(PROT_NONE reservation)",
                detail: io::Error::last_os_error().to_string(),
            });
        }
        let guard = RawMmapGuard {
            // SAFETY: checked non-null and != MAP_FAILED above.
            reservation: unsafe { NonNull::new_unchecked(raw_ptr) },
            reservation_bytes,
            armed: true,
        };

        let raw_addr = raw_ptr as usize;
        let inner_addr = (raw_addr + base_page + (huge - 1)) & !(huge - 1);
        debug_assert_eq!(inner_addr % huge, 0);
        debug_assert!(inner_addr >= raw_addr + base_page);
        debug_assert!(inner_addr + bytes + base_page <= raw_addr + reservation_bytes);
        let data_ptr = inner_addr as *mut c_void;

        // SAFETY: `[data_ptr, data_ptr + bytes)` lies strictly inside our `mmap` reservation.
        if unsafe { libc::mprotect(data_ptr, bytes, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
            return Err(ThpArenaError::SyscallFailed {
                op: "mprotect(PROT_READ|PROT_WRITE)",
                detail: io::Error::last_os_error().to_string(),
            });
        }

        // SAFETY: `[data_ptr, data_ptr + bytes)` is a live RW mapping owned exclusively by us.
        // Prevent any concurrent `fork()` (e.g. subprocess spawn) from COW-sharing a DMA-pinned
        // RDMA arena or splitting its 2 MiB PMDs (`mapcount` stays strictly 1).
        if unsafe { libc::madvise(data_ptr, bytes, libc::MADV_DONTFORK) } != 0 {
            return Err(ThpArenaError::SyscallFailed {
                op: "madvise(MADV_DONTFORK)",
                detail: io::Error::last_os_error().to_string(),
            });
        }

        // SAFETY: `[data_ptr, data_ptr + bytes)` is a live RW mapping owned exclusively by us.
        if unsafe { libc::madvise(data_ptr, bytes, libc::MADV_HUGEPAGE) } != 0 {
            return Err(ThpArenaError::SyscallFailed {
                op: "madvise(MADV_HUGEPAGE)",
                detail: io::Error::last_os_error().to_string(),
            });
        }

        // Fault every base page deterministically (zero-filled anonymous memory) before collapse.
        let mut offset = 0usize;
        while offset < bytes {
            // SAFETY: `offset < bytes` and `[data_ptr, data_ptr + bytes)` is RW and owned exclusively.
            unsafe {
                std::ptr::write_volatile((inner_addr as *mut u8).add(offset), 0u8);
            }
            offset += base_page;
        }

        // Certify 100% 2 MiB THP backing via /proc/self/smaps. If MADV_HUGEPAGE fault-in
        // already produced 100% 2 MiB PMDs we avoid redundant compaction; otherwise invoke
        // MADV_COLLAPSE synchronously and re-certify via smaps (zero 4 KiB fallback).
        let smaps = match sys
            .read_self_smaps_for(inner_addr, bytes)
            .and_then(|text| verify_smaps_thp(&text, inner_addr, bytes))
        {
            Ok(check) => check,
            Err(_) => {
                // SAFETY: `[data_ptr, data_ptr + bytes)` is a live 2 MiB-aligned RW anonymous VMA.
                unsafe { sys.collapse_huge_pages(data_ptr, bytes)? };
                let smaps_text = sys.read_self_smaps_for(inner_addr, bytes)?;
                verify_smaps_thp(&smaps_text, inner_addr, bytes)?
            }
        };

        let (reservation, reservation_bytes) = guard.disarm();
        // SAFETY: `inner_addr` is non-null (aligned inside a valid non-null mmap reservation).
        let data = unsafe { NonNull::new_unchecked(inner_addr as *mut u8) };

        memory_ledger::record_tagged(Space::Pinned, -1, inner_addr, bytes, tag);

        Ok(Self {
            reservation,
            reservation_bytes,
            data,
            bytes,
            tag,
            admission,
            smaps,
        })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.data.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.data.as_ptr()
    }

    pub fn as_void_ptr(&mut self) -> *mut c_void {
        self.data.as_ptr().cast()
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `[data, data + bytes)` is exclusively owned, RW, and initialized.
        unsafe { std::slice::from_raw_parts(self.data.as_ptr(), self.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: exclusive `&mut self` guarantees no aliasing references.
        unsafe { std::slice::from_raw_parts_mut(self.data.as_ptr(), self.bytes) }
    }

    pub fn tag(&self) -> Tag {
        self.tag
    }

    pub fn admission(&self) -> ThpAdmissionReport {
        self.admission
    }

    pub fn smaps_check(&self) -> SmapsVmaCheck {
        self.smaps
    }
}

impl Drop for ThpHostArena {
    fn drop(&mut self) {
        let addr = self.data.as_ptr() as usize;
        // SAFETY: `reservation` and `reservation_bytes` came directly from `mmap` and are owned exclusively.
        let rc = unsafe { libc::munmap(self.reservation.as_ptr(), self.reservation_bytes) };
        if rc != 0 {
            tracing::error!(
                error = %io::Error::last_os_error(),
                addr = format_args!("{addr:#x}"),
                bytes = self.bytes,
                "munmap failed releasing THP host arena"
            );
        } else {
            memory_ledger::record_released(addr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeThpSystem {
        base_page: usize,
        enabled: String,
        pmd_size: u64,
        meminfo: String,
        zoneinfo: String,
        overcommit: i32,
        memlock: Option<u64>,
        smaps_override: Option<String>,
        synthetic_thp_smaps: bool,
        collapse_error: Option<String>,
    }

    impl FakeThpSystem {
        fn healthy() -> Self {
            Self {
                base_page: 4096,
                enabled: "always [madvise] never\n".into(),
                pmd_size: REMOTE_ARENA_THP_BYTES as u64,
                meminfo: "\
MemTotal:       196608000 kB\n\
MemFree:        100000000 kB\n\
MemAvailable:   120000000 kB\n\
Inactive(file):  30000000 kB\n\
CommitLimit:     98304000 kB\n\
Committed_AS:    10000000 kB\n"
                    .into(),
                zoneinfo: "  low 31\n  high 48\n  low 2\n  high 5\n".into(),
                overcommit: 0,
                memlock: None,
                smaps_override: None,
                synthetic_thp_smaps: false,
                collapse_error: None,
            }
        }

        fn synthetic_thp() -> Self {
            let mut s = Self::healthy();
            s.synthetic_thp_smaps = true;
            s
        }
    }

    impl ThpSystem for FakeThpSystem {
        fn base_page_size(&self) -> Result<usize, ThpArenaError> {
            Ok(self.base_page)
        }
        fn read_thp_enabled(&self) -> Result<String, ThpArenaError> {
            Ok(self.enabled.clone())
        }
        fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> {
            Ok(self.pmd_size)
        }
        fn read_meminfo(&self) -> Result<String, ThpArenaError> {
            Ok(self.meminfo.clone())
        }
        fn read_zoneinfo(&self) -> Result<String, ThpArenaError> {
            Ok(self.zoneinfo.clone())
        }
        fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> {
            Ok(self.overcommit)
        }
        fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> {
            Ok(self.memlock)
        }
        fn read_self_smaps(&self) -> Result<String, ThpArenaError> {
            match &self.smaps_override {
                Some(text) => Ok(text.clone()),
                None => LinuxThpSystem.read_self_smaps(),
            }
        }
        fn read_self_smaps_for(&self, start: usize, bytes: usize) -> Result<String, ThpArenaError> {
            if self.synthetic_thp_smaps {
                let kib = bytes / 1024;
                return Ok(format!(
                    "{start:x}-{:x} rw-p 00000000 00:00 0\n\
Size:               {kib} kB\n\
KernelPageSize:        4 kB\n\
MMUPageSize:           4 kB\n\
Rss:                {kib} kB\n\
AnonHugePages:      {kib} kB\n\
VmFlags: rd wr mr mw me ac sd hg\n",
                    start + bytes
                ));
            }
            self.read_self_smaps()
        }
        unsafe fn collapse_huge_pages(
            &self,
            ptr: *mut c_void,
            bytes: usize,
        ) -> Result<(), ThpArenaError> {
            if let Some(detail) = &self.collapse_error {
                return Err(ThpArenaError::SyscallFailed {
                    op: "madvise(MADV_COLLAPSE)",
                    detail: detail.clone(),
                });
            }
            if self.smaps_override.is_some() || self.synthetic_thp_smaps {
                return Ok(());
            }
            // SAFETY: delegates to real Linux MADV_COLLAPSE on live caller VMA.
            unsafe { LinuxThpSystem.collapse_huge_pages(ptr, bytes) }
        }
    }

    #[test]
    fn zoneinfo_and_thp_mode_parsers_match_r2_contract() {
        let zones = "  low 31\n  high 48\n  high: 600\n  low 2\n  high 5\n";
        assert_eq!(parse_zoneinfo_watermark_pages(zones).unwrap(), 20);
        assert!(verify_thp_enabled_mode("always [madvise] never\n").is_ok());
        assert!(verify_thp_enabled_mode("[always] madvise never\n").is_ok());
        assert!(matches!(
            verify_thp_enabled_mode("always madvise [never]\n"),
            Err(ThpArenaError::ThpUnavailable { .. })
        ));
    }

    #[test]
    fn refuses_unaligned_size_thp_disabled_wrong_pmd_headroom_and_memlock() {
        let healthy = FakeThpSystem::healthy();
        // Unaligned / zero sizes refused cleanly.
        assert!(matches!(
            check_thp_admission(0, &healthy),
            Err(ThpArenaError::InvalidSize { bytes: 0 })
        ));
        assert!(matches!(
            check_thp_admission(4096, &healthy),
            Err(ThpArenaError::InvalidSize { bytes: 4096 })
        ));
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES + 4096, &healthy),
            Err(ThpArenaError::InvalidSize { .. })
        ));

        // THP disabled ([never]) refused (no 4 KiB fallback!).
        let mut disabled = FakeThpSystem::healthy();
        disabled.enabled = "always madvise [never]\n".into();
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES, &disabled),
            Err(ThpArenaError::ThpUnavailable { .. })
        ));

        // Non-2 MiB PMD size refused.
        let mut wrong_pmd = FakeThpSystem::healthy();
        wrong_pmd.pmd_size = 64 * 1024;
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES, &wrong_pmd),
            Err(ThpArenaError::ThpUnavailable { .. })
        ));

        // Insufficient RLIMIT_MEMLOCK refused.
        let mut low_memlock = FakeThpSystem::healthy();
        low_memlock.memlock = Some(1024 * 1024);
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES, &low_memlock),
            Err(ThpArenaError::MemlockInsufficient { .. })
        ));

        // Insufficient MemAvailable refused.
        let mut tight = FakeThpSystem::healthy();
        tight.meminfo = "\
MemTotal:       10000 kB\n\
MemFree:         1000 kB\n\
MemAvailable:    1000 kB\n\
Inactive(file):  1000 kB\n\
CommitLimit:    10000 kB\n\
Committed_AS:    1000 kB\n"
            .into();
        assert!(matches!(
            check_thp_admission(REMOTE_ARENA_THP_BYTES, &tight),
            Err(ThpArenaError::InsufficientHeadroom { .. })
        ));
    }

    #[test]
    fn smaps_verifier_rejects_partial_thp_and_4k_fallback() {
        let start = 0x7f00_0020_0000usize;
        let bytes = 2 * REMOTE_ARENA_THP_BYTES; // 4096 kB
        let good = format!(
            "{start:x}-{:x} rw-p 00000000 00:00 0\n\
Size:               4096 kB\n\
KernelPageSize:        4 kB\n\
MMUPageSize:           4 kB\n\
Rss:                4096 kB\n\
AnonHugePages:      4096 kB\n\
VmFlags: rd wr mr mw me ac hg\n",
            start + bytes
        );
        let check = verify_smaps_thp(&good, start, bytes).unwrap();
        assert_eq!(check.rss_kib, 4096);
        assert_eq!(check.anon_huge_kib, 4096);
        assert!(!check.nohuge_flag);

        // Partial THP (half 4 KiB fallback) MUST be refused.
        let partial = good.replace("AnonHugePages:      4096 kB", "AnonHugePages:      2048 kB");
        assert!(matches!(
            verify_smaps_thp(&partial, start, bytes),
            Err(ThpArenaError::SmapsVerificationFailed { .. })
        ));

        // 0 AnonHugePages (pure 4 KiB fallback) MUST be refused.
        let four_k = good.replace("AnonHugePages:      4096 kB", "AnonHugePages:         0 kB");
        assert!(matches!(
            verify_smaps_thp(&four_k, start, bytes),
            Err(ThpArenaError::SmapsVerificationFailed { .. })
        ));

        // `nh` (MADV_NOHUGEPAGE) flag MUST be refused.
        let nohuge = good.replace("hg", "nh");
        assert!(matches!(
            verify_smaps_thp(&nohuge, start, bytes),
            Err(ThpArenaError::SmapsVerificationFailed { .. })
        ));
    }

    #[test]
    fn smaps_refusal_unmaps_cleanly_with_zero_ledger_leak() {
        let _ledger = memory_ledger::test_guard();
        let mut fake = FakeThpSystem::healthy();
        fake.smaps_override = Some(
            "7f0000000000-7f0000200000 rw-p 00000000 00:00 0\nRss: 2048 kB\nAnonHugePages: 0 kB\n"
                .into(),
        );
        let test_tag = Tag::new(
            cuteafd_core::memory_layout::MemoryKind::Prefix,
            "remote-arena/test-smaps-refusal",
        );
        let err = ThpHostArena::allocate_with_system(test_tag, REMOTE_ARENA_THP_BYTES, &fake)
            .err()
            .expect("smaps failure must refuse allocation");
        assert!(matches!(err, ThpArenaError::SmapsVerificationFailed { .. }));
        // No leaked ledger entry on refusal.
        let leaked = memory_ledger::allocations()
            .into_iter()
            .filter(|rec| rec.key.tag == test_tag)
            .count();
        assert_eq!(leaked, 0);
    }

    #[test]
    fn collapse_enomem_refuses_cleanly_with_zero_ledger_leak() {
        let _ledger = memory_ledger::test_guard();
        let mut fake = FakeThpSystem::healthy();
        fake.smaps_override = Some(
            "7f0000000000-7f0000200000 rw-p 00000000 00:00 0\nRss: 2048 kB\nAnonHugePages: 0 kB\n"
                .into(),
        );
        fake.collapse_error = Some("Cannot allocate memory (os error 12)".into());
        let err = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            REMOTE_ARENA_THP_BYTES,
            &fake,
        )
        .err()
        .expect("MADV_COLLAPSE ENOMEM must refuse cleanly");
        assert!(matches!(
            err,
            ThpArenaError::SyscallFailed {
                op: "madvise(MADV_COLLAPSE)",
                ..
            }
        ));
        assert!(matches!(
            err.to_refusal(),
            RemoteArenaRefusal::ThpUnavailable { .. }
        ));
    }

    #[test]
    fn deterministic_2mib_aligned_allocation_and_ledger_lifecycle() {
        // Exercises real mmap + PROT_NONE guard isolation + 2 MiB alignment + MADV_DONTFORK +
        // MADV_HUGEPAGE + fault-in + memory_ledger recording/retirement independent of host fragmentation.
        let _ledger = memory_ledger::test_guard();
        let bytes = 2 * REMOTE_ARENA_THP_BYTES; // 4 MiB
        let sys = FakeThpSystem::synthetic_thp();
        let mut arena =
            ThpHostArena::allocate_with_system(RemoteArenaOwner::Kv.tag(), bytes, &sys)
                .expect("synthetic THP allocation must succeed");
        let ptr = arena.as_ptr() as usize;
        assert_eq!(ptr % REMOTE_ARENA_THP_BYTES, 0, "arena base must be 2 MiB aligned");
        assert_eq!(arena.len(), bytes);
        assert_eq!(arena.smaps_check().anon_huge_kib, (bytes / 1024) as u64);
        assert_eq!(arena.smaps_check().rss_kib, (bytes / 1024) as u64);
        assert_eq!(memory_ledger::tag_of(ptr), Some(RemoteArenaOwner::Kv.tag()));
        // Verify writable across the 2 MiB boundary.
        arena.as_mut_slice()[0] = 0x5a;
        arena.as_mut_slice()[REMOTE_ARENA_THP_BYTES] = 0xa5;
        arena.as_mut_slice()[bytes - 1] = 0x3c;
        assert_eq!(arena.as_slice()[0], 0x5a);
        assert_eq!(arena.as_slice()[REMOTE_ARENA_THP_BYTES], 0xa5);
        assert_eq!(arena.as_slice()[bytes - 1], 0x3c);
        drop(arena);
        assert_eq!(
            memory_ledger::tag_of(ptr),
            None,
            "dropping THP arena must retire its memory_ledger entry"
        );
    }

    #[test]
    fn real_linux_2mib_thp_allocation_or_clean_refusal() {
        // Exercises real Linux /proc/self/smaps + MADV_COLLAPSE path: either certifies genuine
        // 100% 2 MiB AnonHugePages backing or cleanly refuses without 4 KiB fallback or leaks.
        let _ledger = memory_ledger::test_guard();
        let bytes = REMOTE_ARENA_THP_BYTES; // 2 MiB
        let tag = Tag::new(
            cuteafd_core::memory_layout::MemoryKind::Prefix,
            "remote-arena/test-real-linux-thp",
        );
        match ThpHostArena::allocate_with_system(tag, bytes, &LinuxThpSystem) {
            Ok(arena) => {
                let ptr = arena.as_ptr() as usize;
                assert_eq!(ptr % REMOTE_ARENA_THP_BYTES, 0);
                assert_eq!(arena.smaps_check().anon_huge_kib, (bytes / 1024) as u64);
                assert_eq!(arena.smaps_check().rss_kib, (bytes / 1024) as u64);
                assert_eq!(memory_ledger::tag_of(ptr), Some(tag));
                drop(arena);
                assert_eq!(memory_ledger::tag_of(ptr), None);
            }
            Err(
                err @ (ThpArenaError::ThpUnavailable { .. }
                | ThpArenaError::SyscallFailed {
                    op: "madvise(MADV_COLLAPSE)",
                    ..
                }),
            ) => {
                // Host THP disabled or buddy allocator momentarily fragmented (zero order-9
                // blocks): verify fail-closed refusal (no 4 KiB fallback) and zero ledger leak.
                assert!(matches!(
                    err.to_refusal(),
                    RemoteArenaRefusal::ThpUnavailable { .. }
                ));
                let leaked = memory_ledger::allocations()
                    .into_iter()
                    .filter(|rec| rec.key.tag == tag)
                    .count();
                assert_eq!(leaked, 0);
            }
            Err(other) => panic!("unexpected THP allocation error: {other}"),
        }
    }
}
