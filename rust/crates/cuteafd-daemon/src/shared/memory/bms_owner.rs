//! The one allocation path of Design B BMS storage (#495): every family allocates its open
//! pages, seal list, launch rows and staging slots here, under the ledger owner guard of the
//! shared name, so the memory reconciliation's owner rows (`/v1/memory`) and the BMS
//! qualification ledger always see them. A family never takes a BMS owner guard itself.
use super::device::{Allocation, Device};
use anyhow::Result;

/// A BMS storage owner and the shared name `/v1/memory` reports it under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum BmsOwner {
    /// Open-page staging ([`cuteafd_core::KV_BMS_STAGING_OWNER`]).
    OpenPages,
    /// Seal list ([`cuteafd_core::KV_BMS_SEAL_LIST_OWNER`]).
    SealList,
    /// Launch rows ([`cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER`]).
    LaunchRows,
    /// Staging slot tables ([`cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER`]).
    StagingSlots,
}

impl BmsOwner {
    pub(crate) const ALL: [Self; 4] = [Self::OpenPages, Self::SealList, Self::LaunchRows, Self::StagingSlots];

    /// The shared owner name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::OpenPages => cuteafd_core::KV_BMS_STAGING_OWNER,
            Self::SealList => cuteafd_core::KV_BMS_SEAL_LIST_OWNER,
            Self::LaunchRows => cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER,
            Self::StagingSlots => cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER,
        }
    }

    /// The owner a plan names `name` (an admitted owner group); `None` for any other group.
    pub(crate) fn named(name: &str) -> Option<Self> { Self::ALL.into_iter().find(|owner| owner.name() == name) }

    /// Run `allocate` (a pinned or mapped allocation, or a family allocator) with this owner's
    /// ledger guard held: every allocation it makes is owned by the shared name.
    pub(crate) fn owns<T>(self, allocate: impl FnOnce() -> T) -> T {
        let _owner = cuteafd_ffi::memory_ledger::owner(self.name());
        allocate()
    }
}

impl<'a> Allocation<'a> {
    /// Device memory on `device` holding `tag`, owned by the BMS `owner`.
    #[track_caller]
    pub fn bms(device: Device<'a>, owner: BmsOwner, bytes: usize, tag: super::Tag) -> Result<Self> {
        let _owner = cuteafd_ffi::memory_ledger::owner(owner.name());
        Self::new(device, bytes, tag)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    /// Every BMS owner reaches `/v1/memory`: allocations made under it appear in the
    /// reconciliation's owner rows of their device with their bytes, one row per owner.
    #[test]
    fn bms_owners_publish_their_allocations_in_the_memory_owner_rows() {
        use cuteafd_ffi::memory_ledger::{record_released, record_tagged, Space};
        let device = 49_501;
        let base = 0x4950_0000_0000usize;
        let mut pointers = Vec::new();
        for (at, owner) in BmsOwner::ALL.into_iter().enumerate() {
            for copy in 0..2 {
                let pointer = base + at * 16 + copy;
                owner.owns(|| record_tagged(Space::Device, device, pointer, 4096 * (at + 1), super::super::TEST));
                pointers.push(pointer);
            }
        }
        let rows = crate::shared::memory_report::reconcile::ledger_owner_rows(
            &cuteafd_ffi::memory_ledger::allocations(), device);
        pointers.into_iter().for_each(record_released);
        let mut expected = BmsOwner::ALL.into_iter().enumerate().map(|(at, owner)| serde_json::json!({
            "owner": owner.name(), "bytes": 2 * 4096 * (at + 1), "allocations": 2})).collect::<Vec<_>>();
        expected.sort_by(|a, b| a["owner"].as_str().cmp(&b["owner"].as_str()));
        assert_eq!(rows, expected);
        assert!(BmsOwner::ALL.into_iter().all(|owner| BmsOwner::named(owner.name()) == Some(owner)));
        assert_eq!(BmsOwner::named("kv bms mark segments"), None);
        assert_eq!(BmsOwner::ALL.map(BmsOwner::name),
            ["kv bms open pages", "kv bms seal list", "kv bms launch rows", "kv bms staging slots"]);
    }

    /// The families with BMS pages, by the source directories that allocate their storage.
    const BMS_FAMILIES: &[&str] = &["ernie55_flash", "glm5", "glm5_flash", "hy4", "hy4_common", "hy4_flash",
        "inkling2", "kimi_k3", "lfm3", "mimo_v2", "minimax_m3", "muse_spark", "qwen3_5", "qwen4", "step5"];

    /// Owner guards families take for non-BMS owners: `(file, guard argument)`. A new entry is a
    /// review point: BMS storage never takes its guard outside this module.
    const NON_BMS_OWNER_GUARDS: &[(&str, &str)] = &[
        ("deepseek_v41/v41_native_serve/admission.rs", "&label"),
        ("glm5/engine.rs", "\"glm.usage.lookup\""),
        ("glm5/engine.rs", "&format!(\"glm.usage.{kind}.{slot}\")"),
        ("glm5/weights.rs", "\"glm.load.rope_alpha\""),
        ("mimo_v2/engine.rs", "\"mimo/transport/peer\""),
        ("mimo_v2/engine.rs", "&format!(\"mimo/owner-{rank}/state.prefill_kv_wide\")"),
        ("mimo_v2/engine.rs", "&format!(\"{prefix}.{name}\")"),
        ("mimo_v2/engine.rs", "&table_owner"),
        ("mimo_v2/engine/tp2.rs", "\"mimo/transport/tp2-routes\""),
        ("mimo_v2/mod.rs", "&label"),
    ];

    fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() { sources(&path, out) } else if path.extension().is_some_and(|ext| ext == "rs") { out.push(path) }
        }
    }

    /// `text` without its `#[cfg(test)]` modules (fixtures may build BMS storage directly).
    fn production(text: &str) -> String {
        let mut out = String::new();
        let mut rest = text;
        while let Some(at) = rest.find("#[cfg(test)]") {
            let after = rest[at + "#[cfg(test)]".len()..].trim_start();
            let after = after.strip_prefix("pub(super) ").or_else(|| after.strip_prefix("pub(crate) ")).unwrap_or(after);
            out.push_str(&rest[..at]);
            if !after.starts_with("mod ") {
                out.push_str("#[cfg(test)]");
                rest = &rest[at + "#[cfg(test)]".len()..];
                continue;
            }
            let body = &rest[rest.len() - after.len()..];
            let Some(open) = body.find(['{', ';']) else { break };
            if body.as_bytes()[open] == b';' { rest = &body[open + 1..]; continue; }
            let mut depth = 0usize;
            let mut end = body.len();
            for (offset, byte) in body.bytes().enumerate().skip(open) {
                match byte {
                    b'{' => depth += 1,
                    b'}' => { depth -= 1; if depth == 0 { end = offset + 1; break; } }
                    _ => {}
                }
            }
            rest = &body[end..];
        }
        out.push_str(rest);
        out
    }

    /// Whether `label` names BMS storage: a BMS open-page, seal-list, launch-row or staging tag.
    fn bms_storage_label(label: &str) -> bool {
        let label = label.to_ascii_lowercase().replace(['-', '_', '.', '/'], " ");
        label.contains("bms") && ["open pages", "staging", "seal list", "launch rows"].iter().any(|part| label.contains(part))
    }

    /// Whether the tag at byte `at` names its [`BmsOwner`]: one appears after the statement's
    /// start (the previous `;`, `{` or `}`) and after the previous tag, so each BMS tag of a
    /// struct literal or table names its own owner.
    fn names_its_owner(text: &str, at: usize) -> bool {
        let start = text[..at].rfind([';', '{', '}']).map_or(0, |at| at + 1);
        let start = text[start..at].rfind("Tag::").map_or(start, |previous| start + previous + "Tag::".len());
        text[start..at].contains("BmsOwner::")
    }

    /// No family can allocate BMS storage the `/v1/memory` owner rows miss: every BMS storage
    /// tag (a BMS-named label, or one built from a shared BMS owner constant) names its
    /// [`BmsOwner`], every family with BMS pages allocates through it, and no family takes a
    /// BMS owner guard itself.
    #[test]
    fn every_bms_family_allocates_its_storage_through_the_owned_path() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/families");
        let mut files = Vec::new();
        sources(&root, &mut files);
        let mut problems = Vec::new();
        let mut guards = Vec::new();
        let mut owned = std::collections::BTreeSet::new();
        for path in &files {
            let rel = path.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
            if rel.ends_with("tests.rs") || rel.contains("/tests/") { continue; }
            let text = production(&std::fs::read_to_string(path).unwrap());
            let text = text.as_str();
            if text.contains("BmsOwner::") { owned.insert(rel.split('/').next().unwrap().to_string()); }
            for (at, _) in text.match_indices("Tag::") {
                let call = &text[at..];
                let Some(open) = call.find('(') else { continue };
                let close = call[open..].find(')').map_or(call.len(), |close| open + close);
                let argument = &call[open + 1..close];
                let named = argument.contains("KV_BMS_")
                    || argument.split('"').skip(1).step_by(2).any(bms_storage_label);
                if named && !names_its_owner(text, at) {
                    problems.push(format!("{rel}: BMS storage tag {argument} allocated without its BmsOwner"));
                }
            }
            for (at, _) in text.match_indices("memory_ledger::owner(") {
                let call = &text[at + "memory_ledger::owner(".len()..];
                let argument = call[..call.find(");").unwrap_or(call.len())].trim();
                guards.push((rel.clone(), argument.to_string()));
                if !NON_BMS_OWNER_GUARDS.contains(&(rel.as_str(), argument)) {
                    problems.push(format!("{rel}: owner guard ({argument}) outside the BMS owner path and the non-BMS list"));
                }
            }
        }
        for family in BMS_FAMILIES {
            if !owned.contains(*family) { problems.push(format!("{family}: allocates no BMS storage through BmsOwner")); }
        }
        for (file, argument) in NON_BMS_OWNER_GUARDS {
            if !guards.iter().any(|(rel, found)| rel == file && found == argument) {
                problems.push(format!("stale non-BMS owner guard entry {file} ({argument})"));
            }
        }
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }
}
