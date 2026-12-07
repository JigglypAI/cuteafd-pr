//! Direct Kimi EXLR8-v4 K2 shared-expert projections, ABI version 1.
//!
//! Binds 1:1 to `sparkinfer-glmrt`'s frozen `b12x/integration/cuteafd/pmul_k2_contract.py`:
//! - 24 static coordinator SM120 exports:
//!   `kimi_pmul1x_k2_shared_{gate_up,down}_{full,tp2}_{ingress,core,egress}[_live]`
//! - Wrapper signature: `(module, pointer operands..., i32 rows, cudaStream_t)`
//! - Quantized persistent weight storage: raw packed K2 U8 units (`229,376 B/unit`,
//!   `48` units full / `24` units per TP2 rank) + F16 scales + I8 signs, zero dequant cache.
//! - Critical TP2 reduction order: each rank runs `down_tp2_ingress` -> `down_tp2_core`
//!   producing `partial[M, 7168] f32`, then TP2 sums the F32 partials across ranks
//!   **before** calling `down_tp2_egress(summed f32, sv_block f16, signs_out i8, y f32)`.

use crate::{
    programs::{BoundProgram, ProgramSpec, Programs, Scalar},
    CuteafdDeviceBuffer, NativeLibrary,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::ffi::c_void;

pub const PREFIX: &str = "kimi_pmul1x_k2_shared_";
pub const ABI_VERSION: u64 = 1;
pub const HIDDEN: usize = 7168;
pub const INTERMEDIATE: usize = 6144;
pub const UNIT: usize = 128;
pub const TILE_BYTES: usize = 64;
pub const UNITS: usize = INTERMEDIATE / UNIT; // 48
pub const UNIT_BYTES: usize = HIDDEN * UNIT / 256 * TILE_BYTES; // 229_376
pub const BLOCK_COUNT: usize = HIDDEN / UNIT; // 56
pub const BLOCK_SCALE_BYTES: usize = BLOCK_COUNT * 2; // 112
pub const SIGN_BYTES: usize = HIDDEN; // 7_168
pub const MAX_ROWS: usize = 4096;
pub const MAX_LIVE_ROWS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SharedK2Projection {
    GateUp,
    Down,
}

impl SharedK2Projection {
    pub const ALL: [Self; 2] = [Self::GateUp, Self::Down];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GateUp => "gate_up",
            Self::Down => "down",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SharedK2Stage {
    Ingress,
    Core,
    Egress,
}

impl SharedK2Stage {
    pub const ALL: [Self; 3] = [Self::Ingress, Self::Core, Self::Egress];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ingress => "ingress",
            Self::Core => "core",
            Self::Egress => "egress",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperandSpec {
    pub name: &'static str,
    pub dtype: &'static str,
    pub shape: String,
    pub role: &'static str,
    pub align: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SharedK2Spec {
    pub projection: SharedK2Projection,
    pub tp: usize,
    pub stage: SharedK2Stage,
    pub live: bool,
}

impl SharedK2Spec {
    pub fn new(
        projection: SharedK2Projection,
        tp: usize,
        stage: SharedK2Stage,
        live: bool,
    ) -> Result<Self> {
        ensure!(
            matches!(tp, 1 | 2),
            "unsupported Kimi K2 shared TP world {tp}; expected 1 or 2"
        );
        Ok(Self {
            projection,
            tp,
            stage,
            live,
        })
    }

    pub const fn is_down(self) -> bool {
        matches!(self.projection, SharedK2Projection::Down)
    }

    pub const fn width(self) -> usize {
        INTERMEDIATE / self.tp
    }

    /// `(k, n)` matrix dimensions matching `pmul_k2_contract.py`.
    pub const fn shape(self) -> (usize, usize) {
        let width = self.width();
        if self.is_down() {
            (width, HIDDEN)
        } else {
            (HIDDEN, width)
        }
    }

    pub const fn max_rows(self) -> usize {
        if self.live {
            MAX_LIVE_ROWS
        } else {
            MAX_ROWS
        }
    }

    pub fn name(self) -> String {
        let shard = if self.tp == 1 { "full" } else { "tp2" };
        let live = if self.live { "_live" } else { "" };
        format!(
            "{PREFIX}{}_{shard}_{}{live}",
            self.projection.as_str(),
            self.stage.as_str()
        )
    }

    pub fn operands(self) -> Vec<OperandSpec> {
        let (k, n) = self.shape();
        let read = |name: &'static str, dtype: &'static str, shape: String| OperandSpec {
            name,
            dtype,
            shape,
            role: "in",
            align: 16,
        };
        let write = |name: &'static str, dtype: &'static str, shape: String| OperandSpec {
            name,
            dtype,
            shape,
            role: "out",
            align: 16,
        };
        let rotated = format!("[rows,{k}]");
        let projected = format!("[rows,{n}]");
        let mut ops = match (self.stage, self.is_down()) {
            (SharedK2Stage::Ingress, false) => vec![
                read("x", "bfloat16", rotated.clone()),
                read("signs_in", "int8", format!("[{k}]")),
                write("rot", "float16", rotated),
            ],
            (SharedK2Stage::Ingress, true) => vec![
                read("x", "bfloat16", rotated.clone()),
                read("suh", "float16", format!("[{k}]")),
                write("rot", "float16", rotated),
            ],
            (SharedK2Stage::Core, false) => vec![
                read("rot", "float16", rotated),
                read("packed", "uint8", format!("[{}]", k * n / 4)),
                read("su_block", "float16", format!("[{}]", k / UNIT)),
                write("partial", "float32", projected),
            ],
            (SharedK2Stage::Core, true) => vec![
                read("rot", "float16", rotated),
                read("packed", "uint8", format!("[{}]", k * n / 4)),
                write("partial", "float32", projected),
            ],
            (SharedK2Stage::Egress, false) => vec![
                read("partial", "float32", projected.clone()),
                read("svh", "float16", format!("[{n}]")),
                write("y", "bfloat16", projected),
            ],
            (SharedK2Stage::Egress, true) => vec![
                read("summed", "float32", projected.clone()),
                read("sv_block", "float16", format!("[{}]", n / UNIT)),
                read("signs_out", "int8", format!("[{n}]")),
                write("y", "float32", projected),
            ],
        };
        if self.live {
            ops.push(OperandSpec {
                name: "d_live_rows",
                dtype: "int32",
                shape: "[1]".into(),
                role: "in",
                align: 4,
            });
        }
        ops
    }

    pub fn pointer_names(self) -> Vec<&'static str> {
        self.operands().into_iter().map(|op| op.name).collect()
    }

    pub fn geometry(self) -> Value {
        let (k, n) = self.shape();
        json!({
            "abi_version": ABI_VERSION,
            "sm": 120,
            "role": "coordinator",
            "projection": self.projection.as_str(),
            "tp": self.tp,
            "stage": self.stage.as_str(),
            "device_live": self.live,
            "k": k,
            "n": n,
            "tile_bytes": TILE_BYTES,
            "max_rows": self.max_rows(),
        })
    }

    /// Returns `(rot_bytes, partial_bytes)` matching `pmul_k2_contract.py::workspace_bytes`.
    pub fn workspace_bytes(self, rows: usize) -> Result<(usize, usize)> {
        let limit = self.max_rows();
        ensure!(
            (1..=limit).contains(&rows),
            "expected capacity 1..={limit}, got {rows}"
        );
        let (k, n) = self.shape();
        let rot = rows
            .checked_mul(k)
            .and_then(|v| v.checked_mul(2))
            .context("SharedK2 rot workspace overflow")?;
        let partial = rows
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .context("SharedK2 partial workspace overflow")?;
        Ok((rot, partial))
    }

    pub fn packed_bytes(self) -> usize {
        let (k, n) = self.shape();
        k * n / 4
    }
}

/// All 24 frozen K2 shared-expert program specifications, in contract order.
pub fn inventory() -> Vec<SharedK2Spec> {
    let mut specs = Vec::with_capacity(24);
    for projection in SharedK2Projection::ALL {
        for tp in [1usize, 2] {
            for stage in SharedK2Stage::ALL {
                for live in [false, true] {
                    specs.push(SharedK2Spec {
                        projection,
                        tp,
                        stage,
                        live,
                    });
                }
            }
        }
    }
    specs
}

/// The 12 specs required by a single TP world (`tp = 1` or `tp = 2`).
pub fn inventory_for_tp(tp: usize) -> Result<Vec<SharedK2Spec>> {
    ensure!(
        matches!(tp, 1 | 2),
        "unsupported Kimi K2 shared TP world {tp}; expected 1 or 2"
    );
    Ok(inventory()
        .into_iter()
        .filter(|spec| spec.tp == tp)
        .collect())
}

/// Validate one JSON program manifest entry against its frozen [`SharedK2Spec`].
pub fn validate_entry(entry: &Value, spec: SharedK2Spec) -> Result<()> {
    let expected_name = spec.name();
    let name = entry["name"]
        .as_str()
        .context("missing PMUL K2 shared program name")?;
    ensure!(
        name == expected_name,
        "PMUL K2 shared program name {name:?} differs from expected {expected_name:?}"
    );
    let cap_ok = entry
        .get("capacity_rows")
        .and_then(Value::as_u64)
        .is_none_or(|rows| rows == spec.max_rows() as u64);
    let op_ok = entry
        .get("op")
        .and_then(Value::as_str)
        .is_none_or(|op| op == "pmul_k2_shared");
    ensure!(
        entry["card_plans"].is_null()
            && entry["geometry"] == spec.geometry()
            && cap_ok
            && op_ok,
        "{name}: incompatible PMUL K2 shared geometry, op, capacity_rows, or card_plans"
    );
    let expected_ops = spec.operands();
    let ptrs = entry["pointers"]
        .as_array()
        .with_context(|| format!("{name}: missing pointer descriptors"))?;
    ensure!(
        ptrs.len() == expected_ops.len(),
        "{name}: expected {} pointers, found {}",
        expected_ops.len(),
        ptrs.len()
    );
    for (p, op) in ptrs.iter().zip(&expected_ops) {
        let align_ok = p
            .get("align")
            .and_then(Value::as_u64)
            .is_none_or(|a| a == op.align as u64);
        ensure!(
            p["name"] == op.name
                && p["dtype"] == op.dtype
                && p["shape"] == op.shape
                && p["role"] == op.role
                && align_ok,
            "{name}: invalid PMUL K2 shared pointer descriptor for {}",
            op.name
        );
    }
    let scalars = entry["scalars"]
        .as_array()
        .with_context(|| format!("{name}: missing scalar descriptors"))?;
    ensure!(
        scalars.len() == 1 && scalars[0]["name"] == "rows" && scalars[0]["type"] == "int32",
        "{name}: expected single int32 rows scalar"
    );
    if let Some(scratch) = entry.get("scratch_bytes_at_capacity").and_then(Value::as_object) {
        ensure!(
            scratch.is_empty(),
            "{name}: PMUL K2 shared kernels must declare zero internal scratch (rot/partial are explicit operands)"
        );
    }
    Ok(())
}

/// Offline manifest inspection status for `cuteafd plan` before `#395` symbols are installed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManifestStatus {
    /// All 12 `kimi_pmul1x_k2_shared_*` exports for `tp` exist and pass frozen ABI checks.
    Complete,
    /// Zero `kimi_pmul1x_k2_shared_*` exports for `tp` exist in `PROGRAMS.json` (pre-#395 build).
    Absent,
}

/// Inspect a `PROGRAMS.json` manifest for `tp ∈ {1, 2}`.
///
/// Fails closed if any `kimi_pmul1x_k2_shared_*` entry is unrecognized, malformed, or only
/// partially exported for `tp`. Returns `Ok(ManifestStatus::Absent)` only when no unrecognized
/// `kimi_pmul1x_k2_shared_*` entries exist and none of the 12 exports for `tp` are present yet.
pub fn check_manifest(manifest: &Value, tp: usize) -> Result<ManifestStatus> {
    let specs = inventory_for_tp(tp)?;
    let programs = manifest["programs"]
        .as_array()
        .context("PROGRAMS.json missing programs array")?;
    let expected: std::collections::HashSet<String> =
        inventory().iter().map(|spec| spec.name()).collect();
    if let Some(stray) = programs
        .iter()
        .filter_map(|entry| entry["name"].as_str())
        .find(|name| name.starts_with(PREFIX) && !expected.contains(*name))
    {
        bail!("unexpected PMUL K2 shared program {stray:?}");
    }
    let mut found = 0usize;
    let mut missing = Vec::new();
    for spec in &specs {
        let name = spec.name();
        let matches: Vec<_> = programs
            .iter()
            .filter(|entry| entry["name"].as_str() == Some(name.as_str()))
            .collect();
        match matches.len() {
            0 => missing.push(name),
            1 => {
                validate_entry(matches[0], *spec)?;
                found += 1;
            }
            n => bail!("{name}: duplicate PMUL K2 shared program entries ({n})"),
        }
    }
    if found == 0 {
        Ok(ManifestStatus::Absent)
    } else if missing.is_empty() {
        Ok(ManifestStatus::Complete)
    } else {
        bail!(
            "incomplete PMUL K2 shared program set for TP{tp}: missing {}",
            missing.join(", ")
        )
    }
}

fn validate_program_spec(spec: &ProgramSpec, expected: SharedK2Spec) -> Result<()> {
    let expected_name = expected.name();
    ensure!(
        spec.name == expected_name,
        "PMUL K2 shared table entry {} differs from expected {expected_name}",
        spec.name
    );
    ensure!(
        spec.geometry == expected.geometry()
            && spec.capacity_rows == expected.max_rows() as u32
            && spec.scratch.is_empty(),
        "{expected_name}: native table geometry, capacity_rows, or scratch differs from frozen ABI v1"
    );
    let expected_ptrs: Vec<&str> = expected.pointer_names();
    ensure!(
        spec.pointers.len() == expected_ptrs.len()
            && spec
                .pointers
                .iter()
                .zip(&expected_ptrs)
                .all(|(actual, want)| actual == want)
            && spec.scalar_kinds == [b'i'],
        "{expected_name}: native table pointer/scalar ABI differs from frozen pmul_k2_contract.py"
    );
    Ok(())
}

/// Bound SM120 coordinator programs for Kimi EXLR8-v4 K2 shared experts at one TP world (`1` or `2`).
pub struct SharedK2Programs<'a> {
    library: &'a NativeLibrary,
    device: i32,
    tp: usize,
    gu_ingress: BoundProgram<'a>,
    gu_core: BoundProgram<'a>,
    gu_egress: BoundProgram<'a>,
    down_ingress: BoundProgram<'a>,
    down_core: BoundProgram<'a>,
    down_egress: BoundProgram<'a>,
    gu_ingress_live: BoundProgram<'a>,
    gu_core_live: BoundProgram<'a>,
    gu_egress_live: BoundProgram<'a>,
    down_ingress_live: BoundProgram<'a>,
    down_core_live: BoundProgram<'a>,
    down_egress_live: BoundProgram<'a>,
}

impl<'a> SharedK2Programs<'a> {
    /// Fail-closed runtime binder: requires all 12 `kimi_pmul1x_k2_shared_*` exports for `tp`
    /// (`6` ordinary + `6` `_live`) on an SM120 coordinator device.
    pub fn load(programs: &'a Programs<'a>, tp: usize) -> Result<Self> {
        ensure!(
            matches!(tp, 1 | 2),
            "Kimi K2 shared experts require TP1 or TP2, got TP{tp}"
        );
        let library = programs.library();
        let device = library.cuda_get_device()?;
        super::pmul1x::Role::Rtx.require_device(library, device)?;
        let specs = inventory_for_tp(tp)?;
        let missing: Vec<String> = specs
            .iter()
            .map(|spec| spec.name())
            .filter(|name| !programs.contains(name))
            .collect();
        ensure!(
            missing.is_empty(),
            "Kimi EXLR8-v4 K2 shared-expert kernels not exported in PROGRAMS.json for TP{tp} (requires #395 native pmul_k2 AOT exports): missing {}",
            missing.join(", ")
        );
        let bind = |projection, stage, live| -> Result<BoundProgram<'a>> {
            let expected = SharedK2Spec::new(projection, tp, stage, live)?;
            let name = expected.name();
            let spec = programs.spec(&name)?;
            validate_program_spec(spec, expected)?;
            let ptrs = expected.pointer_names();
            programs.bound(&name, &ptrs)
        };
        Ok(Self {
            library,
            device,
            tp,
            gu_ingress: bind(SharedK2Projection::GateUp, SharedK2Stage::Ingress, false)?,
            gu_core: bind(SharedK2Projection::GateUp, SharedK2Stage::Core, false)?,
            gu_egress: bind(SharedK2Projection::GateUp, SharedK2Stage::Egress, false)?,
            down_ingress: bind(SharedK2Projection::Down, SharedK2Stage::Ingress, false)?,
            down_core: bind(SharedK2Projection::Down, SharedK2Stage::Core, false)?,
            down_egress: bind(SharedK2Projection::Down, SharedK2Stage::Egress, false)?,
            gu_ingress_live: bind(SharedK2Projection::GateUp, SharedK2Stage::Ingress, true)?,
            gu_core_live: bind(SharedK2Projection::GateUp, SharedK2Stage::Core, true)?,
            gu_egress_live: bind(SharedK2Projection::GateUp, SharedK2Stage::Egress, true)?,
            down_ingress_live: bind(SharedK2Projection::Down, SharedK2Stage::Ingress, true)?,
            down_core_live: bind(SharedK2Projection::Down, SharedK2Stage::Core, true)?,
            down_egress_live: bind(SharedK2Projection::Down, SharedK2Stage::Egress, true)?,
        })
    }

    pub const fn tp(&self) -> usize {
        self.tp
    }

    pub const fn width(&self) -> usize {
        INTERMEDIATE / self.tp
    }

    pub const fn device(&self) -> i32 {
        self.device
    }

    pub const fn packed_bytes(&self) -> usize {
        HIDDEN * self.width() / 4
    }

    fn check_device(&self) -> Result<()> {
        ensure!(
            self.library.cuda_get_device()? == self.device,
            "PMUL K2 shared kernel launched on a different device than bound"
        );
        Ok(())
    }

    /// # Safety
    /// All device buffers must remain live on `self.device` until `stream` completes;
    /// outputs must be disjoint from inputs.
    pub unsafe fn gu_ingress(
        &self,
        rows: usize,
        x: CuteafdDeviceBuffer,
        signs_in: CuteafdDeviceBuffer,
        rot: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!((1..=MAX_ROWS).contains(&rows), "SharedK2 gu_ingress rows {rows} outside 1..={MAX_ROWS}");
        self.check_device()?;
        validate_operands(
            &[x, signs_in, rot],
            &[rows * HIDDEN * 2, SIGN_BYTES, rows * HIDDEN * 2],
            &[16, 16, 16],
            self.device,
            "gu_ingress",
        )?;
        // SAFETY: validated device, alignments, extents, and row bounds above.
        unsafe {
            self.gu_ingress.launch(
                &[x.ptr, signs_in.ptr, rot.ptr],
                &[Scalar::I32(i32::try_from(rows)?)],
                stream,
            )
        }
    }

    /// # Safety
    /// Same as [`Self::gu_ingress`]; `d_live_rows` holds `0..=capacity` as one `i32` on `self.device`.
    pub unsafe fn gu_ingress_live(
        &self,
        capacity: usize,
        x: CuteafdDeviceBuffer,
        signs_in: CuteafdDeviceBuffer,
        rot: CuteafdDeviceBuffer,
        d_live_rows: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_LIVE_ROWS).contains(&capacity),
            "SharedK2 gu_ingress_live capacity {capacity} outside 1..={MAX_LIVE_ROWS}"
        );
        self.check_device()?;
        validate_operands(
            &[x, signs_in, rot, d_live_rows],
            &[capacity * HIDDEN * 2, SIGN_BYTES, capacity * HIDDEN * 2, 4],
            &[16, 16, 16, 4],
            self.device,
            "gu_ingress_live",
        )?;
        // SAFETY: validated device, alignments, extents, and capacity bounds above.
        unsafe {
            self.gu_ingress_live.launch(
                &[x.ptr, signs_in.ptr, rot.ptr, d_live_rows.ptr],
                &[Scalar::I32(i32::try_from(capacity)?)],
                stream,
            )
        }
    }

    /// # Safety
    /// All device buffers must remain live on `self.device` until `stream` completes;
    /// `partial` must be disjoint from inputs.
    pub unsafe fn gu_core(
        &self,
        rows: usize,
        rot: CuteafdDeviceBuffer,
        packed: CuteafdDeviceBuffer,
        su_block: CuteafdDeviceBuffer,
        partial: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!((1..=MAX_ROWS).contains(&rows), "SharedK2 gu_core rows {rows} outside 1..={MAX_ROWS}");
        self.check_device()?;
        let width = self.width();
        validate_operands(
            &[rot, packed, su_block, partial],
            &[
                rows * HIDDEN * 2,
                self.packed_bytes(),
                BLOCK_SCALE_BYTES,
                rows * width * 4,
            ],
            &[16, 16, 16, 16],
            self.device,
            "gu_core",
        )?;
        // SAFETY: validated device, alignments, extents, and row bounds above.
        unsafe {
            self.gu_core.launch(
                &[rot.ptr, packed.ptr, su_block.ptr, partial.ptr],
                &[Scalar::I32(i32::try_from(rows)?)],
                stream,
            )
        }
    }

    /// # Safety
    /// Same as [`Self::gu_core`]; `d_live_rows` holds `0..=capacity` as one `i32` on `self.device`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gu_core_live(
        &self,
        capacity: usize,
        rot: CuteafdDeviceBuffer,
        packed: CuteafdDeviceBuffer,
        su_block: CuteafdDeviceBuffer,
        partial: CuteafdDeviceBuffer,
        d_live_rows: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_LIVE_ROWS).contains(&capacity),
            "SharedK2 gu_core_live capacity {capacity} outside 1..={MAX_LIVE_ROWS}"
        );
        self.check_device()?;
        let width = self.width();
        validate_operands(
            &[rot, packed, su_block, partial, d_live_rows],
            &[
                capacity * HIDDEN * 2,
                self.packed_bytes(),
                BLOCK_SCALE_BYTES,
                capacity * width * 4,
                4,
            ],
            &[16, 16, 16, 16, 4],
            self.device,
            "gu_core_live",
        )?;
        // SAFETY: validated device, alignments, extents, and capacity bounds above.
        unsafe {
            self.gu_core_live.launch(
                &[rot.ptr, packed.ptr, su_block.ptr, partial.ptr, d_live_rows.ptr],
                &[Scalar::I32(i32::try_from(capacity)?)],
                stream,
            )
        }
    }

    /// # Safety
    /// All device buffers must remain live on `self.device` until `stream` completes;
    /// `y` must be disjoint from inputs.
    pub unsafe fn gu_egress(
        &self,
        rows: usize,
        partial: CuteafdDeviceBuffer,
        svh: CuteafdDeviceBuffer,
        y: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!((1..=MAX_ROWS).contains(&rows), "SharedK2 gu_egress rows {rows} outside 1..={MAX_ROWS}");
        self.check_device()?;
        let width = self.width();
        validate_operands(
            &[partial, svh, y],
            &[rows * width * 4, width * 2, rows * width * 2],
            &[16, 16, 16],
            self.device,
            "gu_egress",
        )?;
        // SAFETY: validated device, alignments, extents, and row bounds above.
        unsafe {
            self.gu_egress.launch(
                &[partial.ptr, svh.ptr, y.ptr],
                &[Scalar::I32(i32::try_from(rows)?)],
                stream,
            )
        }
    }

    /// # Safety
    /// Same as [`Self::gu_egress`]; `d_live_rows` holds `0..=capacity` as one `i32` on `self.device`.
    pub unsafe fn gu_egress_live(
        &self,
        capacity: usize,
        partial: CuteafdDeviceBuffer,
        svh: CuteafdDeviceBuffer,
        y: CuteafdDeviceBuffer,
        d_live_rows: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_LIVE_ROWS).contains(&capacity),
            "SharedK2 gu_egress_live capacity {capacity} outside 1..={MAX_LIVE_ROWS}"
        );
        self.check_device()?;
        let width = self.width();
        validate_operands(
            &[partial, svh, y, d_live_rows],
            &[capacity * width * 4, width * 2, capacity * width * 2, 4],
            &[16, 16, 16, 4],
            self.device,
            "gu_egress_live",
        )?;
        // SAFETY: validated device, alignments, extents, and capacity bounds above.
        unsafe {
            self.gu_egress_live.launch(
                &[partial.ptr, svh.ptr, y.ptr, d_live_rows.ptr],
                &[Scalar::I32(i32::try_from(capacity)?)],
                stream,
            )
        }
    }

    /// # Safety
    /// All device buffers must remain live on `self.device` until `stream` completes;
    /// `rot` must be disjoint from inputs.
    pub unsafe fn down_ingress(
        &self,
        rows: usize,
        x: CuteafdDeviceBuffer,
        suh: CuteafdDeviceBuffer,
        rot: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!((1..=MAX_ROWS).contains(&rows), "SharedK2 down_ingress rows {rows} outside 1..={MAX_ROWS}");
        self.check_device()?;
        let width = self.width();
        validate_operands(
            &[x, suh, rot],
            &[rows * width * 2, width * 2, rows * width * 2],
            &[16, 16, 16],
            self.device,
            "down_ingress",
        )?;
        // SAFETY: validated device, alignments, extents, and row bounds above.
        unsafe {
            self.down_ingress.launch(
                &[x.ptr, suh.ptr, rot.ptr],
                &[Scalar::I32(i32::try_from(rows)?)],
                stream,
            )
        }
    }

    /// # Safety
    /// Same as [`Self::down_ingress`]; `d_live_rows` holds `0..=capacity` as one `i32` on `self.device`.
    pub unsafe fn down_ingress_live(
        &self,
        capacity: usize,
        x: CuteafdDeviceBuffer,
        suh: CuteafdDeviceBuffer,
        rot: CuteafdDeviceBuffer,
        d_live_rows: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_LIVE_ROWS).contains(&capacity),
            "SharedK2 down_ingress_live capacity {capacity} outside 1..={MAX_LIVE_ROWS}"
        );
        self.check_device()?;
        let width = self.width();
        validate_operands(
            &[x, suh, rot, d_live_rows],
            &[capacity * width * 2, width * 2, capacity * width * 2, 4],
            &[16, 16, 16, 4],
            self.device,
            "down_ingress_live",
        )?;
        // SAFETY: validated device, alignments, extents, and capacity bounds above.
        unsafe {
            self.down_ingress_live.launch(
                &[x.ptr, suh.ptr, rot.ptr, d_live_rows.ptr],
                &[Scalar::I32(i32::try_from(capacity)?)],
                stream,
            )
        }
    }

    /// # Safety
    /// All device buffers must remain live on `self.device` until `stream` completes;
    /// `partial` must be disjoint from inputs.
    pub unsafe fn down_core(
        &self,
        rows: usize,
        rot: CuteafdDeviceBuffer,
        packed: CuteafdDeviceBuffer,
        partial: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!((1..=MAX_ROWS).contains(&rows), "SharedK2 down_core rows {rows} outside 1..={MAX_ROWS}");
        self.check_device()?;
        let width = self.width();
        validate_operands(
            &[rot, packed, partial],
            &[rows * width * 2, self.packed_bytes(), rows * HIDDEN * 4],
            &[16, 16, 16],
            self.device,
            "down_core",
        )?;
        // SAFETY: validated device, alignments, extents, and row bounds above.
        unsafe {
            self.down_core.launch(
                &[rot.ptr, packed.ptr, partial.ptr],
                &[Scalar::I32(i32::try_from(rows)?)],
                stream,
            )
        }
    }

    /// # Safety
    /// Same as [`Self::down_core`]; `d_live_rows` holds `0..=capacity` as one `i32` on `self.device`.
    pub unsafe fn down_core_live(
        &self,
        capacity: usize,
        rot: CuteafdDeviceBuffer,
        packed: CuteafdDeviceBuffer,
        partial: CuteafdDeviceBuffer,
        d_live_rows: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_LIVE_ROWS).contains(&capacity),
            "SharedK2 down_core_live capacity {capacity} outside 1..={MAX_LIVE_ROWS}"
        );
        self.check_device()?;
        let width = self.width();
        validate_operands(
            &[rot, packed, partial, d_live_rows],
            &[
                capacity * width * 2,
                self.packed_bytes(),
                capacity * HIDDEN * 4,
                4,
            ],
            &[16, 16, 16, 4],
            self.device,
            "down_core_live",
        )?;
        // SAFETY: validated device, alignments, extents, and capacity bounds above.
        unsafe {
            self.down_core_live.launch(
                &[rot.ptr, packed.ptr, partial.ptr, d_live_rows.ptr],
                &[Scalar::I32(i32::try_from(capacity)?)],
                stream,
            )
        }
    }

    /// # Safety
    /// All device buffers must remain live on `self.device` until `stream` completes;
    /// `y` must be disjoint from `summed` (on TP2, `summed` MUST already be the F32 sum of
    /// rank 0 and rank 1 `down_core` partials!).
    pub unsafe fn down_egress(
        &self,
        rows: usize,
        summed: CuteafdDeviceBuffer,
        sv_block: CuteafdDeviceBuffer,
        signs_out: CuteafdDeviceBuffer,
        y: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!((1..=MAX_ROWS).contains(&rows), "SharedK2 down_egress rows {rows} outside 1..={MAX_ROWS}");
        self.check_device()?;
        ensure!(
            summed.ptr != y.ptr,
            "SharedK2 down_egress requires disjoint summed input and y output"
        );
        validate_operands(
            &[summed, sv_block, signs_out, y],
            &[rows * HIDDEN * 4, BLOCK_SCALE_BYTES, SIGN_BYTES, rows * HIDDEN * 4],
            &[16, 16, 16, 16],
            self.device,
            "down_egress",
        )?;
        // SAFETY: validated device, alignments, extents, disjointness, and row bounds above.
        unsafe {
            self.down_egress.launch(
                &[summed.ptr, sv_block.ptr, signs_out.ptr, y.ptr],
                &[Scalar::I32(i32::try_from(rows)?)],
                stream,
            )
        }
    }

    /// # Safety
    /// Same as [`Self::down_egress`]; `d_live_rows` holds `0..=capacity` as one `i32` on `self.device`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn down_egress_live(
        &self,
        capacity: usize,
        summed: CuteafdDeviceBuffer,
        sv_block: CuteafdDeviceBuffer,
        signs_out: CuteafdDeviceBuffer,
        y: CuteafdDeviceBuffer,
        d_live_rows: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_LIVE_ROWS).contains(&capacity),
            "SharedK2 down_egress_live capacity {capacity} outside 1..={MAX_LIVE_ROWS}"
        );
        self.check_device()?;
        ensure!(
            summed.ptr != y.ptr,
            "SharedK2 down_egress_live requires disjoint summed input and y output"
        );
        validate_operands(
            &[summed, sv_block, signs_out, y, d_live_rows],
            &[
                capacity * HIDDEN * 4,
                BLOCK_SCALE_BYTES,
                SIGN_BYTES,
                capacity * HIDDEN * 4,
                4,
            ],
            &[16, 16, 16, 16, 4],
            self.device,
            "down_egress_live",
        )?;
        // SAFETY: validated device, alignments, extents, disjointness, and capacity bounds above.
        unsafe {
            self.down_egress_live.launch(
                &[
                    summed.ptr,
                    sv_block.ptr,
                    signs_out.ptr,
                    y.ptr,
                    d_live_rows.ptr,
                ],
                &[Scalar::I32(i32::try_from(capacity)?)],
                stream,
            )
        }
    }
}

fn validate_operands<const N: usize>(
    buffers: &[CuteafdDeviceBuffer; N],
    bytes: &[usize; N],
    aligns: &[usize; N],
    device: i32,
    stage: &str,
) -> Result<()> {
    for (i, ((&b, &n), &align)) in buffers.iter().zip(bytes).zip(aligns).enumerate() {
        let addr = b.ptr as usize;
        ensure!(
            addr != 0
                && addr % align == 0
                && addr.checked_add(n).is_some()
                && b.device_id == device
                && b.bytes >= n,
            "invalid SharedK2 {stage} operand {i}: need {n} bytes aligned to {align} on device {device}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest_entry(spec: SharedK2Spec) -> Value {
        let pointers: Vec<Value> = spec
            .operands()
            .into_iter()
            .map(|op| {
                json!({
                    "name": op.name,
                    "dtype": op.dtype,
                    "shape": op.shape,
                    "role": op.role,
                    "align": op.align,
                })
            })
            .collect();
        json!({
            "name": spec.name(),
            "capacity_rows": spec.max_rows(),
            "pointers": pointers,
            "scalars": [{"name": "rows", "type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "geometry": spec.geometry(),
        })
    }

    #[test]
    fn frozen_inventory_has_all_24_specs_matching_pmul_k2_contract() -> Result<()> {
        let all = inventory();
        assert_eq!(all.len(), 24);
        assert_eq!(UNITS, 48);
        assert_eq!(UNIT_BYTES, 229_376);
        assert_eq!(BLOCK_SCALE_BYTES, 112);

        let names: Vec<String> = all.iter().map(|s| s.name()).collect();
        assert_eq!(names[0], "kimi_pmul1x_k2_shared_gate_up_full_ingress");
        assert_eq!(names[1], "kimi_pmul1x_k2_shared_gate_up_full_ingress_live");
        assert_eq!(names[23], "kimi_pmul1x_k2_shared_down_tp2_egress_live");
        let unique: std::collections::BTreeSet<_> = names.iter().collect();
        assert_eq!(unique.len(), 24);

        for spec in &all {
            let entry = manifest_entry(*spec);
            validate_entry(&entry, *spec)?;
            assert_eq!(
                spec.packed_bytes(),
                if spec.tp == 1 { 11_010_048 } else { 5_505_024 }
            );
            let (rot, partial) = spec.workspace_bytes(spec.max_rows())?;
            let (k, n) = spec.shape();
            assert_eq!(rot, 2 * spec.max_rows() * k);
            assert_eq!(partial, 4 * spec.max_rows() * n);
            assert!(spec.workspace_bytes(0).is_err());
            assert!(spec.workspace_bytes(spec.max_rows() + 1).is_err());
            if spec.live {
                let last = spec.operands().pop().unwrap();
                assert_eq!((last.name, last.dtype, last.shape.as_str(), last.align), ("d_live_rows", "int32", "[1]", 4));
            }
        }
        Ok(())
    }

    #[test]
    fn check_manifest_distinguishes_complete_absent_partial_and_malformed() -> Result<()> {
        let empty = json!({"programs": []});
        assert_eq!(check_manifest(&empty, 1)?, ManifestStatus::Absent);
        assert_eq!(check_manifest(&empty, 2)?, ManifestStatus::Absent);

        let full_tp2 = json!({
            "programs": inventory_for_tp(2)?.into_iter().map(manifest_entry).collect::<Vec<_>>()
        });
        assert_eq!(check_manifest(&full_tp2, 2)?, ManifestStatus::Complete);
        assert_eq!(check_manifest(&full_tp2, 1)?, ManifestStatus::Absent);

        // Removing one export must fail closed, never degrade to Absent.
        let mut partial = full_tp2.clone();
        partial["programs"].as_array_mut().unwrap().pop();
        let err = check_manifest(&partial, 2).unwrap_err();
        assert!(err.to_string().contains("incomplete PMUL K2 shared program set"), "{err}");

        // Drift in dtype, alignment, geometry, or internal scratch must fail closed.
        let spec = SharedK2Spec::new(SharedK2Projection::Down, 2, SharedK2Stage::Egress, true)?;
        let base = manifest_entry(spec);
        for (path, bad_value) in [
            ("/pointers/0/name", json!("partial")),
            ("/pointers/3/dtype", json!("bfloat16")),
            ("/pointers/4/align", json!(16)),
            ("/geometry/tile_bytes", json!(48)),
            ("/scalars/0/type", json!("int64")),
            ("/capacity_rows", json!(4096)),
        ] {
            let mut mutated = base.clone();
            *mutated.pointer_mut(path).unwrap() = bad_value;
            assert!(validate_entry(&mutated, spec).is_err(), "{path}");
        }
        let mut with_scratch = base;
        with_scratch["scratch_bytes_at_capacity"] = json!({"rot": 16});
        assert!(validate_entry(&with_scratch, spec).is_err());
        Ok(())
    }

    #[test]
    fn check_manifest_fails_closed_on_unrecognized_prefix_entry() -> Result<()> {
        let bogus_only = json!({
            "programs": [{"name": "kimi_pmul1x_k2_shared_bogus"}]
        });
        for tp in [1usize, 2] {
            let err = check_manifest(&bogus_only, tp).unwrap_err();
            assert!(
                err.to_string()
                    .contains("unexpected PMUL K2 shared program \"kimi_pmul1x_k2_shared_bogus\""),
                "TP{tp}: {err}"
            );
        }

        // Unrecognized entry alongside a complete TP2 set must also fail closed.
        let mut complete_plus_bogus = json!({
            "programs": inventory_for_tp(2)?.into_iter().map(manifest_entry).collect::<Vec<_>>()
        });
        complete_plus_bogus["programs"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name": "kimi_pmul1x_k2_shared_bogus"}));
        let err = check_manifest(&complete_plus_bogus, 2).unwrap_err();
        assert!(
            err.to_string()
                .contains("unexpected PMUL K2 shared program \"kimi_pmul1x_k2_shared_bogus\""),
            "{err}"
        );
        Ok(())
    }

    #[test]
    fn operand_alignment_validation_enforces_4_for_live_and_16_for_tensors() {
        let buf = |addr: usize, bytes: usize| CuteafdDeviceBuffer {
            ptr: addr as *mut c_void,
            bytes,
            device_id: 0,
            flags: 0,
        };
        assert!(validate_operands(&[buf(0x100, 64), buf(0x204, 4)], &[64, 4], &[16, 4], 0, "t").is_ok());
        assert!(validate_operands(&[buf(0x104, 64), buf(0x204, 4)], &[64, 4], &[16, 4], 0, "t").is_err());
        assert!(validate_operands(&[buf(0x100, 64), buf(0x202, 4)], &[64, 4], &[16, 4], 0, "t").is_err());
        assert!(validate_operands(&[buf(0x100, 63), buf(0x204, 4)], &[64, 4], &[16, 4], 0, "t").is_err());
    }
}
