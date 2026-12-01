//! The programs of each MLA record of Kimi K3 / K3.1, by full export name.
use std::collections::{BTreeMap, BTreeSet};

use anyhow::{ensure, Context, Result};
use cuteafd_core::{coordinator_programs::program_namespace, check_installed_programs, InstalledProgramErrors, MlaKvLayout, PhysicalKvLayout};

use crate::placement::ProgramSet;

/// Every Kimi K3 / K3.1 program that reads or writes `record` pages, by full name: the target's
/// and the MLA DFlash2 drafters'. A name has the record's [`MlaKvLayout::program_suffix`] in a
/// fixed place, often mid-name, so no prefix or suffix rule finds it: `_fp8_weights` names a
/// weight format and `_kv576`/`_kv640` a stride.
pub fn record_programs(record: MlaKvLayout) -> Vec<String> {
    let mut names = target_programs(record);
    names.extend(drafter_programs(record));
    names
}

/// The target's: readers, context partials, gathers and writers.
fn target_programs(record: MlaKvLayout) -> Vec<String> {
    let tag = record.program_suffix();
    let mut names = Vec::new();
    for heads in ["", "_h96"] {
        for rows in [64, 128] {
            names.extend(["decode", "verify"].map(|mode| format!("kimik3_dense_mla_{mode}{heads}{tag}_m{rows}")));
        }
        names.push(format!("kimik3_dense_mla_extend{heads}{tag}_m4096"));
        names.extend([64, 128, 4096].map(|rows| format!("kimik31_sparse_mla{heads}{tag}_m{rows}")));
    }
    for begin in [0, 48] {
        for rows in [64, 128] {
            names.extend([8, 16].map(|tile| format!("kimik3_mla_partial{tag}_h{begin}_t{tile}_m{rows}")));
        }
        names.extend([64, 128, 4096].map(|rows| format!("kimik31_sparse_mla_partial{tag}_h{begin}_m{rows}")));
    }
    for family in ["kimik3", "kimik31"] {
        names.push(format!("{family}_paged_staging_gather{tag}"));
        names.push(format!("{family}_mla_packed_rank_norm{tag}_m4096"));
    }
    for prefix in ["", "kimik31_"] {
        names.extend([576, 640].map(|stride| format!("{prefix}mla_rank_norm_kv{stride}{tag}_m4096")));
    }
    names
}

/// The MLA DFlash2 drafters' windowed rings: `bf16`, `fp8` and `i8` (no `i4`, no `i8` RoPE).
fn drafter_programs(record: MlaKvLayout) -> Vec<String> {
    let tag = record.program_suffix();
    let mut names = Vec::new();
    if matches!(record, MlaKvLayout::Bf16 | MlaKvLayout::Fp8 | MlaKvLayout::I8) {
        for weights in ["", "_fp8_weights"] {
            names.push(format!("kimik3_mla_draft_producer{weights}{tag}_m64"));
            names.push(format!("kimik31_mla_draft_producer{weights}_causal_h96{tag}_m64"));
        }
        for window in ["full", "w4096"] {
            names.extend(["attention", "partial"].map(|op| format!("kimik3_mla_draft_{op}_{window}{tag}_m64")));
        }
        names.push(format!("kimik31_mla_draft_attention_causal_w1024{tag}_m64"));
    }
    names
}

/// The [`record_programs`] of every integer record. A BF16 or FP8 launch neither classifies them
/// nor is charged for them.
pub fn integer_record_programs() -> BTreeSet<String> {
    MlaKvLayout::ALL.iter().filter(|record| record.int().is_some())
        .flat_map(|record| record_programs(*record)).collect()
}

/// A launch's drafter, as far as KV goes: block dSpark rings are GQA planes, not MLA records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftKv {
    Absent,
    Block,
    Mla(MlaKvLayout),
}

/// Resolve Kimi's [`DraftKv`] from an actual resolved drafter snapshot's `config.json`, using
/// [`cuteafd_core::resolve_active_mla_draft_kv`].
///
/// - Block dSpark snapshots refuse integer MLA `DRAFT_KV_CACHE` values
///   ([`cuteafd_core::KvFormatError::MismatchedIntDraftKv`]) and return `Ok(DraftKv::Block)` for
///   BF16/FP8.
/// - MLA DFlash2 snapshots validate [`crate::formats::dflash::MlaDflashConfig`] and return
///   `Ok(DraftKv::Mla(mla_draft_kv))`.
/// - Checkpoints that are neither kind fail closed.
pub fn resolve_draft_kv_from_snapshot(
    drafter_snapshot: &std::path::Path,
    mla_draft_kv: MlaKvLayout,
) -> Result<DraftKv> {
    let config_path = drafter_snapshot.join("config.json");
    let raw: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("reading {}", config_path.display()))?,
    )
    .with_context(|| format!("parsing {}", config_path.display()))?;
    if crate::families::glm5::draft_representation::is_dspark(&raw) {
        cuteafd_core::resolve_active_mla_draft_kv(
            "Kimi",
            mla_draft_kv,
            cuteafd_core::ResolvedMlaDrafter::NonMla {
                kind: "block dSpark",
                supported: "GQA planes (bf16, fp8)",
            },
        )?;
        Ok(DraftKv::Block)
    } else {
        // Refuses a checkpoint that is neither block dSpark nor MLA DFlash2.
        crate::formats::dflash::MlaDflashConfig::from_json(&raw)?;
        let active = cuteafd_core::resolve_active_mla_draft_kv(
            "Kimi",
            mla_draft_kv,
            cuteafd_core::ResolvedMlaDrafter::Mla,
        )?
        .expect("MLA drafter always yields Some");
        Ok(DraftKv::Mla(active))
    }
}

/// Launch geometry checked against the qualified Kimi integer-KV scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegerKvSetup {
    /// Whether the checkpoint is Kimi K3.1 sparse DSA (`cfg.dsa.is_some()`).
    pub is_k31: bool,
    /// Whether the checkpoint uses a split/compact core (`core.has_split_core()`).
    /// Inspected only for K3 dense (`!is_k31`); K3.1 `original` BF16 core is qualified.
    pub has_split_core: bool,
    /// Number of physical coordinator RTX GPUs (`1` or `2`).
    pub gpus: usize,
    /// Resolved attention placement (`resolve_attention(requested, gpus)`).
    pub attention: crate::placement::AttentionPlacement,
    /// Resolved decode/verify row budget (`DECODE_ROWS`).
    pub decode_rows: usize,
}

/// What one launch stores. Made once, then planning, packing, module charges and loading all use
/// this value, so they can't pick different programs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvFormats {
    target: MlaKvLayout,
    draft: DraftKv,
}

impl KvFormats {
    /// Refuses a drafter record that no MLA DFlash2 ring can store; `i8` is its only integer one.
    pub fn new(target: MlaKvLayout, draft: DraftKv) -> Result<Self> {
        if let DraftKv::Mla(record) = draft {
            ensure!(!drafter_programs(record).is_empty(),
                "Kimi MLA drafter rings store bf16, fp8 or i8 records, not {record}");
        }
        Ok(Self { target, draft })
    }

    pub fn target(self) -> MlaKvLayout { self.target }
    pub fn draft(self) -> DraftKv { self.draft }

    /// Whether the target or the MLA drafter stores an integer record.
    pub fn is_integer(self) -> bool {
        self.target.int().is_some() || matches!(self.draft, DraftKv::Mla(record) if record.int().is_some())
    }

    /// Names the selected integer KV format(s), e.g. `"MLA_KV_CACHE=i8"`, `"DRAFT_KV_CACHE=i8"`,
    /// or `"MLA_KV_CACHE=i4, DRAFT_KV_CACHE=i8"`. Returns `None` for BF16/FP8-only launches.
    pub fn integer_kv_label(self) -> Option<String> {
        let mut parts = Vec::new();
        if self.target.int().is_some() {
            parts.push(format!("MLA_KV_CACHE={}", self.target));
        }
        if let DraftKv::Mla(record) = self.draft {
            if record.int().is_some() {
                parts.push(format!("DRAFT_KV_CACHE={record}"));
            }
        }
        (!parts.is_empty()).then(|| parts.join(", "))
    }

    /// Shared `DECODE_ROWS <= 64` cap check for Kimi integer KV (48 untested `_m128` programs).
    /// Exposed separately so `serve-kimi` can surface the named integer-KV cap before generic
    /// concurrency-demand errors, while keeping all refusal wording in one place.
    pub fn require_qualified_decode_rows(self, decode_rows: usize) -> Result<()> {
        let Some(kv) = self.integer_kv_label() else { return Ok(()); };
        ensure!(
            decode_rows <= 64,
            "Kimi integer KV ({kv}) has not been tested with DECODE_ROWS={decode_rows} (max 64); \
             use DECODE_ROWS=64 or fp8/bf16 KV"
        );
        Ok(())
    }

    /// Shared refusal contract for untested Kimi integer-KV setups.
    ///
    /// BF16 and FP8 launches are unaffected and return `Ok(())` immediately.
    /// Called by launcher (`--resolve-settings-only`), `cuteafd plan`, `serve-kimi`, and `golden`
    /// so every path enforces the exact same qualified scope and names both the refused setting
    /// and the integer format.
    pub fn require_qualified_setup(self, setup: IntegerKvSetup) -> Result<()> {
        let Some(kv) = self.integer_kv_label() else { return Ok(()); };
        // 1. DECODE_ROWS > 64 (48 untested _m128 integer-KV programs).
        self.require_qualified_decode_rows(setup.decode_rows)?;
        // 2. 2-RTX ATTENTION_PLACEMENT=heads or layers (24 untested m64/m4096 integer-KV programs).
        if setup.gpus == 2 {
            ensure!(
                setup.attention == crate::placement::AttentionPlacement::Context,
                "Kimi integer KV ({kv}) has not been tested on 2 RTX GPUs with ATTENTION_PLACEMENT={}; \
                 use ATTENTION_PLACEMENT=auto or context, or fp8/bf16 KV",
                setup.attention
            );
        }
        // 3. K3 dense (non-K3.1) on 1 RTX (retired kimi-k3-min; 1-RTX integer KV is tested on K3.1 only).
        if !setup.is_k31 && setup.gpus == 1 {
            anyhow::bail!(
                "Kimi integer KV ({kv}) has not been tested on 1 RTX GPU with Kimi K3 dense (RTX_GPUS=1); \
                 use 2 RTX GPUs, Kimi K3.1, or fp8/bf16 KV"
            );
        }
        // 4. K3 original BF16 core (has_split_core == false, e.g. Kimi-K3-EXL3-K2;
        //    4 untested kimik3_mla_packed_rank_norm integer-KV programs).
        if !setup.is_k31 && !setup.has_split_core {
            anyhow::bail!(
                "Kimi integer KV ({kv}) has not been tested with Kimi K3 original BF16 core \
                 (has_split_core=false); use a Kimi K3 compact-core checkpoint (e.g. Core-K6), \
                 Kimi K3.1, or fp8/bf16 KV"
            );
        }
        Ok(())
    }

    /// This launch's own KV programs and their records: each kind's complete set, whatever the
    /// layout, because they're published together. Without an MLA drafter it needs none of its.
    pub fn programs(self) -> BTreeMap<String, MlaKvLayout> {
        let mut programs = target_programs(self.target).into_iter().map(|name| (name, self.target)).collect::<BTreeMap<_, _>>();
        if let DraftKv::Mla(record) = self.draft {
            programs.extend(drafter_programs(record).into_iter().map(|name| (name, record)));
        }
        programs
    }

    /// The KV programs this launch leaves out. With BF16 and FP8 only, that's the integer
    /// records', as before; with an integer record, every one that isn't its own.
    pub fn excluded_programs(self) -> BTreeSet<String> {
        if !self.is_integer() { return integer_record_programs(); }
        let own = self.programs();
        MlaKvLayout::ALL.iter().flat_map(|record| record_programs(*record)).filter(|name| !own.contains_key(name)).collect()
    }

    /// `set` without the [`Self::excluded_programs`].
    pub fn launch_programs(self, mut set: ProgramSet) -> ProgramSet {
        let excluded = self.excluded_programs();
        set.names.retain(|name| !excluded.contains(name));
        set.scratch.retain(|(name, _)| !excluded.contains(name));
        set
    }

    /// The module charge of the planner and serve: [`Self::launch_programs`], and the integer
    /// writers a K3 launch with a compact core (`split_core`) loads.
    ///
    /// `set` takes programs by the family a name starts with, which misses K3's compact-core
    /// writers (`mla_rank_norm_kv*`), so no BF16 or FP8 launch is charged for them: a separate
    /// bug (item 126). Integer formats must not widen that gap. K3.1 loads its own
    /// `kimik31_mla_rank_norm_kv*` instead, which its family takes.
    pub fn charged_programs(self, set: ProgramSet, split_core: bool) -> ProgramSet {
        let mut set = self.launch_programs(set);
        if split_core && !set.families.iter().any(|family| family == "kimik31") {
            for name in self.missed_integer_programs() {
                if !set.names.contains(&name) { set.names.push(name); }
            }
        }
        set
    }

    /// This launch's integer programs that no Kimi family's [`ProgramSet`] takes.
    fn missed_integer_programs(self) -> impl Iterator<Item = String> {
        self.programs().into_iter().filter(|(name, record)| record.int().is_some()
            && !matches!(program_namespace(name), Some("kimik3" | "kimik31" | "kimi"))).map(|(name, _)| name)
    }

    /// Checks `manifest`'s entries for an integer launch's own KV programs, before a program table
    /// can merge repeated names. It needs its complete sets, by the shared rule: each program
    /// once, compiled for its record on either card ([`check_installed_programs`]). No other
    /// program may be repeated either, so planning and a start refuse the same manifests. A launch
    /// without an integer record refuses nothing here: its programs are in every build, and the
    /// ones it uses are checked as they load, as before.
    pub fn require_installed(self, manifest: &serde_json::Value) -> Result<()> {
        if !self.is_integer() { return Ok(()); }
        let mut names = BTreeSet::new();
        for entry in manifest["programs"].as_array().context("manifest has no programs")? {
            let name = entry["name"].as_str().context("program without a name")?;
            ensure!(names.insert(name), "program {name} is listed more than once");
        }
        let InstalledProgramErrors { missing, wrong } = check_installed_programs(manifest, &self.programs());
        ensure!(wrong.is_empty(), "Kimi KV records: {}", wrong.join("; "));
        ensure!(missing.is_empty(), "this build doesn't have the complete set of Kimi KV programs for target {} and drafter {:?} \
            (every layout's are published together, and no other record's can replace them): {} missing ({})",
            self.target, self.draft, missing.len(), missing.join(", "));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The published all-family manifest of the placement inputs (`cpu-gate`'s).
    fn installed_manifest() -> Result<serde_json::Value> {
        let path = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;
        Ok(serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?)
    }

    /// Every launch without an integer record.
    fn float_formats() -> impl Iterator<Item = KvFormats> {
        use MlaKvLayout::{Bf16, Fp8};
        [Bf16, Fp8].into_iter().flat_map(|target| [DraftKv::Absent, DraftKv::Block, DraftKv::Mla(Bf16), DraftKv::Mla(Fp8)]
            .map(|draft| KvFormats::new(target, draft).unwrap()))
    }

    /// Every launch with one.
    fn integer_formats() -> Vec<KvFormats> {
        let drafts = [DraftKv::Absent, DraftKv::Block, DraftKv::Mla(MlaKvLayout::Bf16), DraftKv::Mla(MlaKvLayout::Fp8),
            DraftKv::Mla(MlaKvLayout::I8)];
        MlaKvLayout::ALL.iter().flat_map(|&target| drafts.map(|draft| KvFormats::new(target, draft).unwrap()))
            .filter(|formats| formats.is_integer()).collect()
    }

    /// `formats`' own programs, as their exporter records them.
    fn exported(formats: KvFormats) -> Vec<serde_json::Value> {
        formats.programs().into_iter().map(|(name, record)| {
            let geometry = if name.contains("_gather") {
                serde_json::json!({"row_bytes": record.record_bytes(), "page_bytes": 64 * record.record_bytes()})
            } else { serde_json::json!({"kv_cache": record.kernel_kv_cache(true)}) };
            serde_json::json!({"name": name, "geometry": geometry})
        }).collect()
    }

    #[test]
    fn a_launch_keeps_its_own_records_and_no_other_integer_record() {
        let all = MlaKvLayout::ALL.iter().flat_map(|record| record_programs(*record)).collect::<BTreeSet<_>>();
        for formats in float_formats() {
            assert_eq!(formats.excluded_programs(), integer_record_programs(), "{formats:?}");
        }
        assert_eq!(integer_formats().len(), 4 * 5 + 2);
        for formats in integer_formats() {
            let own = formats.programs();
            assert!(own.keys().all(|name| all.contains(name)));
            // Every KV program but its own: BF16's and FP8's too, unless the drafter or target stores them.
            assert_eq!(formats.excluded_programs(), all.iter().filter(|name| !own.contains_key(*name)).cloned().collect(), "{formats:?}");
            assert_eq!(own.keys().filter(|name| name.contains("_mla_draft_")).count(),
                if matches!(formats.draft(), DraftKv::Mla(_)) { 9 } else { 0 }, "{formats:?}");
            let set = formats.launch_programs(ProgramSet::from_names(&["kimik3", "kimik31", "kimi"],
                all.iter().map(String::as_str).chain(["kimik3_new_projection", "kimik3_router_scores"])));
            assert!(set.names.iter().any(|name| name == "kimik3_new_projection"), "an unknown program must stay visible");
            let kept = set.names.iter().filter(|name| all.contains(*name)).cloned().collect::<BTreeSet<_>>();
            assert!(kept.iter().all(|name| own.contains_key(name)), "{formats:?}");
            // Item 126: the family rule misses the target's two K3 compact-core writers, and nothing
            // else. Once it takes them, this fails: then delete this exception.
            let uncharged = own.into_keys().filter(|name| !kept.contains(name)).collect::<BTreeSet<_>>();
            let writers = [576, 640].map(|stride| format!("mla_rank_norm_kv{stride}{}_m4096", formats.target().program_suffix()));
            assert_eq!(uncharged, writers.into(), "{formats:?}");
        }
        for record in [MlaKvLayout::I8RopeI8, MlaKvLayout::I4, MlaKvLayout::I4RopeI8] {
            assert!(KvFormats::new(MlaKvLayout::Fp8, DraftKv::Mla(record)).is_err(), "{record:?}");
        }
    }

    #[test]
    fn an_integer_launch_is_charged_for_the_writers_its_family_names_miss() {
        use cuteafd_ffi::KimiMlaSplit;
        let missed = |formats: KvFormats| formats.missed_integer_programs().collect::<BTreeSet<_>>();
        let all = MlaKvLayout::ALL.iter().flat_map(|record| record_programs(*record)).collect::<BTreeSet<_>>();
        // BF16 and FP8: the same set, whatever the core.
        for (formats, families) in float_formats().into_iter().flat_map(|f| FAMILIES.map(|families| (f, families))) {
            assert!(missed(formats).is_empty(), "{formats:?}");
            let set = ProgramSet::from_names(families, all.iter().map(String::as_str));
            for split_core in [false, true] {
                assert_eq!(formats.charged_programs(set.clone(), split_core), formats.launch_programs(set.clone()), "{formats:?} {families:?}");
            }
        }
        let mut every = BTreeSet::new();
        for formats in integer_formats() {
            let own = missed(formats);
            let target = formats.target();
            // The names the loader asks for: K3's, and K3.1's own.
            let loaded = |k31| [576, 640].map(|stride| KimiMlaSplit::rank_program_name(k31, stride, target));
            assert_eq!(own, if target.int().is_some() { loaded(false).into() } else { [].into() }, "{formats:?}");
            for (families, split_core) in FAMILIES.into_iter().flat_map(|families| [false, true].map(|core| (families, core))) {
                let k31 = families.contains(&"kimik31");
                let set = ProgramSet::from_names(families, all.iter().map(String::as_str));
                let charged = formats.charged_programs(set.clone(), split_core);
                let count = |set: &ProgramSet, name: &String| set.names.iter().filter(|kept| *kept == name).count();
                for name in &own {
                    assert_eq!(count(&charged, name), usize::from(split_core && !k31), "{formats:?} {families:?} {split_core} {name}");
                }
                if k31 { for name in loaded(true) { assert_eq!(count(&charged, &name), 1, "{formats:?} {families:?} {name}"); } }
                // Nothing else is added.
                let mut rest = charged.clone();
                rest.names.retain(|name| !own.contains(name));
                assert_eq!(rest, formats.launch_programs(set.clone()), "{formats:?} {families:?} {split_core}");
                // If the family rule takes them one day, they're still counted once.
                let mut fixed = set;
                fixed.names.extend(own.iter().cloned());
                let fixed = formats.charged_programs(fixed, split_core);
                for name in &own { assert_eq!(count(&fixed, name), 1, "{formats:?} {families:?} {split_core} {name} twice"); }
            }
            every.extend(own);
        }
        // All of them, out of the 161: every other name starts with a Kimi family.
        assert_eq!(every.len(), 8);
        assert_eq!(every, integer_record_programs().into_iter().filter(|name| name.starts_with("mla_")).collect());
    }

    #[test]
    fn an_integer_launch_needs_each_of_its_programs_once_with_its_record() {
        for formats in integer_formats() {
            let programs = exported(formats);
            let check = |programs: &[serde_json::Value]| formats.require_installed(&serde_json::json!({"programs": programs}));
            check(&programs).unwrap_or_else(|error| panic!("{formats:?}: {error:#}"));
            for index in 0..programs.len() {
                let name = programs[index]["name"].as_str().unwrap();
                let refused = |programs: &[serde_json::Value], message: &str| {
                    let error = format!("{:#}", check(programs).expect_err(message));
                    assert!(error.contains(name) && error.contains(message), "{formats:?}: {error}");
                };
                let mut changed = programs.clone();
                let entry = changed.remove(index);
                refused(&changed, "missing");
                // Identical or not, a repeated entry is ambiguous once a table is keyed by name.
                refused(&[&programs[..], std::slice::from_ref(&entry)].concat(), "is listed more than once");
                changed = programs.clone();
                changed[index]["geometry"] = serde_json::json!({"page_rows": 64});
                refused(&changed, "does not say which KV record");
                changed = programs.clone();
                let field = if name.contains("_gather") { "row_bytes" } else { "kv_cache" };
                let record = formats.programs()[name];
                let other = if record == MlaKvLayout::Fp8 { MlaKvLayout::I8 } else { MlaKvLayout::Fp8 };
                changed[index]["geometry"][field] = if field == "row_bytes" { other.record_bytes().into() }
                    else { other.kernel_kv_cache(true).into() };
                refused(&changed, "was compiled for");
                // Valid plans for both cards are accepted. One that a start refuses, or one for
                // another record on either card, is not.
                let right = programs[index]["geometry"].clone();
                let wrong = serde_json::json!({"record_bytes": other.record_bytes()});
                let plans = |first: &serde_json::Value, second: &serde_json::Value| serde_json::json!([
                    {"sm_count": 170, "scratch_bytes_at_capacity": {}, "geometry": first},
                    {"sm_count": 188, "scratch_bytes_at_capacity": {}, "geometry": second}]);
                changed = programs.clone();
                changed[index]["card_plans"] = plans(&right, &right);
                check(&changed).unwrap_or_else(|error| panic!("{formats:?} {name}: {error:#}"));
                for (first, second) in [(&wrong, &right), (&right, &wrong)] {
                    changed[index]["card_plans"] = plans(first, second);
                    refused(&changed, "was compiled for");
                }
                for (first, second) in [(&serde_json::json!({}), &right), (&right, &serde_json::json!({}))] {
                    changed[index]["card_plans"] = plans(first, second);
                    refused(&changed, "does not say which KV record");
                }
                // Without its scratch, only the 188-SM plan is invalid: its format is right.
                let mut invalid = plans(&right, &right);
                invalid[1].as_object_mut().unwrap().remove("scratch_bytes_at_capacity");
                for plans in [invalid, serde_json::Value::Null, serde_json::json!([])] {
                    changed[index]["card_plans"] = plans;
                    refused(&changed, "invalid 170/188-SM card-plan contract");
                }
            }
        }
    }

    #[test]
    fn a_bf16_or_fp8_launch_is_refused_for_no_program_here() {
        // As before: its own programs are checked as they load, and unused ones never are.
        for formats in float_formats() {
            let wrong = record_programs(MlaKvLayout::I8).into_iter().chain(record_programs(MlaKvLayout::Fp8))
                .flat_map(|name| [serde_json::json!({"name": name, "geometry": {"kv_cache": "other"}}), serde_json::json!({"name": name})])
                .collect::<Vec<_>>();
            for programs in [vec![], wrong] {
                formats.require_installed(&serde_json::json!({"programs": programs})).unwrap();
            }
        }
    }

    const FAMILIES: [&[&str]; 4] = [&["kimik3"], &["kimik3", "kimi"], &["kimik3", "kimik31"],
        &["kimik3", "kimik31", "kimi"]];

    #[test]
    fn installed_kimi_record_programs_are_exactly_the_listed_ones() -> Result<()> {
        let manifest = installed_manifest()?;
        let programs = manifest["programs"].as_array().context("installed program inventory")?;
        let published: BTreeSet<&str> = programs.iter().filter_map(|p| p["name"].as_str()).collect();
        let fp8_pages: BTreeSet<&str> = programs.iter().filter(|p| {
            let geometry = &p["geometry"];
            geometry["kv_cache"] == "fp8" || (p["op"] == "paged_staging_gather"
                && geometry["row_bytes"] == MlaKvLayout::Fp8.record_bytes())
        }).filter_map(|p| p["name"].as_str())
            .filter(|name| ["kimik3_", "kimik31_", "mla_"].iter().any(|prefix| name.starts_with(prefix))).collect();
        let listed = record_programs(MlaKvLayout::Fp8);
        assert_eq!(listed.iter().map(String::as_str).collect::<BTreeSet<_>>(), fp8_pages, "listed vs published FP8");
        assert_eq!(listed.len(), fp8_pages.len(), "a name is listed twice");
        for name in record_programs(MlaKvLayout::Bf16) {
            assert!(published.contains(name.as_str()), "{name} is not published");
        }
        // Every integer record is published, each program once. The names are this file's, not the
        // exporter's table, so a name missing or changed on either side fails.
        let integer = integer_record_programs();
        assert_eq!(integer.len(), 161, "unique integer-record programs");
        let exported = programs.iter().filter_map(|p| p["name"].as_str()).filter(|name| integer.contains(*name))
            .collect::<Vec<_>>();
        assert_eq!(exported.len(), integer.len(), "integer-record programs published");
        assert_eq!(exported.into_iter().collect::<BTreeSet<_>>(), integer.iter().map(String::as_str).collect());
        // Nor does the publication have a Kimi integer record this list does not.
        let unlisted = programs.iter().filter(|p| p["geometry"]["kv_cache"].as_str().is_some_and(|kv| kv.starts_with('i')))
            .filter_map(|p| p["name"].as_str()).filter(|name| ["kimik3_", "kimik31_", "mla_"].iter()
                .any(|prefix| name.starts_with(prefix)) && !integer.contains(*name)).collect::<Vec<_>>();
        assert!(unlisted.is_empty(), "unlisted Kimi integer-record programs: {unlisted:?}");
        Ok(())
    }

    #[test]
    fn installed_kimi_launches_are_charged_the_same_with_integer_records_added() -> Result<()> {
        let (manifest, mixed) = crate::plan::testing::kimi_record_manifests(&installed_manifest()?);
        for (families, formats) in FAMILIES.into_iter().flat_map(|families| float_formats().map(move |formats| (families, formats))) {
            let published = ProgramSet::from_manifest(&manifest, families);
            assert_eq!(formats.launch_programs(published.clone()), published, "{families:?}: today's set changed");
            let launch = formats.launch_programs(ProgramSet::from_manifest(&mixed, families));
            assert_eq!(launch, published, "{families:?}: an integer record joined the set");
            assert_eq!(launch.module_bytes(), published.module_bytes(), "{families:?}: module charge");
            // Serve builds its set from the program table's names.
            let names = mixed["programs"].as_array().unwrap().iter().map(|p| p["name"].as_str().unwrap());
            let serve = formats.launch_programs(ProgramSet::from_names(families, names));
            assert_eq!(serve.names, launch.names, "{families:?}: planner and serve differ");
        }
        // Unfiltered, the records do change the charge, so the filter is what keeps it.
        for families in FAMILIES {
            assert!(ProgramSet::from_manifest(&mixed, families).module_bytes()
                > ProgramSet::from_manifest(&manifest, families).module_bytes(), "{families:?}");
        }
        Ok(())
    }

    #[test]
    fn require_qualified_setup_enforces_all_four_refusals_and_preserves_float_kv() {
        use crate::placement::AttentionPlacement::{Context, Heads, Layers};
        let k31_min = IntegerKvSetup { is_k31: true, has_split_core: true, gpus: 1, attention: Heads, decode_rows: 64 };
        let k31_max = IntegerKvSetup { is_k31: true, has_split_core: false, gpus: 2, attention: Context, decode_rows: 64 };
        let k3_max = IntegerKvSetup { is_k31: false, has_split_core: true, gpus: 2, attention: Context, decode_rows: 64 };
        let refused_cases: [(&str, IntegerKvSetup, &str); 5] = [
            ("decode_rows=128", IntegerKvSetup { decode_rows: 128, ..k31_max }, "DECODE_ROWS=128"),
            ("2-rtx heads", IntegerKvSetup { attention: Heads, ..k31_max }, "ATTENTION_PLACEMENT=heads"),
            ("2-rtx layers", IntegerKvSetup { attention: Layers, ..k3_max }, "ATTENTION_PLACEMENT=layers"),
            ("1-rtx k3 dense", IntegerKvSetup { is_k31: false, has_split_core: true, gpus: 1, attention: Heads, decode_rows: 64 }, "RTX_GPUS=1"),
            ("k3 original bf16 core", IntegerKvSetup { has_split_core: false, ..k3_max }, "original BF16 core"),
        ];
        // Every BF16/FP8-only launch passes all qualified and refused setups unchanged.
        for formats in float_formats() {
            assert!(formats.integer_kv_label().is_none(), "{formats:?}");
            for setup in [k31_min, k31_max, k3_max] {
                formats.require_qualified_setup(setup).unwrap();
            }
            for (name, setup, _) in &refused_cases {
                formats.require_qualified_setup(*setup)
                    .unwrap_or_else(|e| panic!("float {formats:?} should allow {name}: {e:#}"));
            }
        }
        // Every integer launch (target i8/i8:i8/i4/i4:i8 and/or draft i8) allows the 3 qualified
        // setups and refuses all 4 untested setups, naming both the setting and the integer format
        // without claiming programs or formats are missing.
        for formats in integer_formats() {
            let label = formats.integer_kv_label().expect("integer kv label");
            for (card, setup) in [("k31-mc-min", k31_min), ("k31-mc-max", k31_max), ("k3-max", k3_max)] {
                formats.require_qualified_setup(setup)
                    .unwrap_or_else(|e| panic!("{formats:?} should allow {card}: {e:#}"));
            }
            for (name, setup, setting_marker) in &refused_cases {
                let err = format!("{:#}", formats.require_qualified_setup(*setup)
                    .expect_err(&format!("{formats:?} must refuse {name}")));
                assert!(err.contains("has not been tested"), "{formats:?} {name}: {err}");
                assert!(err.contains(setting_marker), "{formats:?} {name}: missing {setting_marker} in {err}");
                assert!(err.contains(&label), "{formats:?} {name}: missing {label} in {err}");
                assert!(!err.contains("missing"), "{formats:?} {name}: must not say missing: {err}");
            }
        }
    }

    #[test]
    fn resolve_draft_kv_from_snapshot_distinguishes_dspark_dflash2_and_unknown() {
        let dspark = tempfile::tempdir().unwrap();
        std::fs::write(dspark.path().join("config.json"), serde_json::json!({
            "speculators_model_type": "dspark"
        }).to_string()).unwrap();
        assert_eq!(resolve_draft_kv_from_snapshot(dspark.path(), MlaKvLayout::Fp8).unwrap(), DraftKv::Block);
        assert_eq!(resolve_draft_kv_from_snapshot(dspark.path(), MlaKvLayout::Bf16).unwrap(), DraftKv::Block);
        let err = format!("{:#}", resolve_draft_kv_from_snapshot(dspark.path(), MlaKvLayout::I8).unwrap_err());
        assert!(err.contains("block dSpark") && err.contains("DRAFT_KV_CACHE=i8"), "{err}");

        let dflash = tempfile::tempdir().unwrap();
        std::fs::write(dflash.path().join("config.json"), serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 7168, "intermediate_size": 14336,
            "num_hidden_layers": 5, "num_attention_heads": 64, "num_key_value_heads": 64,
            "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64, "v_head_dim": 128, "rms_norm_eps": 1e-5,
            "vocab_size": 163840, "draft_vocab_size": 163840, "max_position_embeddings": 1048576,
            "num_target_layers": 93,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "sliding_window": 4096, "use_sliding_window": true, "is_causal": false,
            "mla_use_output_gate": false, "attention_bias": false, "hidden_act": "silu", "fc_norm": false,
            "rope_parameters": {
                "rope_type": "yarn", "rope_theta": 50000.0, "factor": 32.0,
                "original_max_position_embeddings": 32768, "beta_fast": 32, "beta_slow": 1,
                "mscale": 1.0, "mscale_all_dim": 1.0
            },
            "dflash_config": {
                "attention_mode": "mla", "block_size": 8, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [0, 1], "mask_token_id": 163592
            }
        }).to_string()).unwrap();
        for layout in [MlaKvLayout::Bf16, MlaKvLayout::Fp8, MlaKvLayout::I8] {
            assert_eq!(resolve_draft_kv_from_snapshot(dflash.path(), layout).unwrap(), DraftKv::Mla(layout));
        }

        let unknown = tempfile::tempdir().unwrap();
        std::fs::write(unknown.path().join("config.json"), "{}").unwrap();
        assert!(resolve_draft_kv_from_snapshot(unknown.path(), MlaKvLayout::Fp8).is_err());
    }
}
