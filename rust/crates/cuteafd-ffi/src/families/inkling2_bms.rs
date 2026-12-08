//! Global BMS writer ABI for released Inkling Small and Mini ranks.
//! Keep the K1 producer separate: it cannot write staging or page headers.
use super::{producers::Precision, records::BmsGeometry, validate_buffers};
use crate::{programs::{Program, ProgramSpec, Programs, Scalar}, CuteafdDeviceBuffer as Buffer};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsStaging, GqaBmsKvLayout};
use std::ffi::c_void;

const PREFIX: &[&str] = &["k", "v", "slots", "cache"];

#[derive(Clone, Copy, Debug)]
pub struct WriterPlan {
    pub geometry: BmsGeometry,
    pub layout: GqaBmsKvLayout,
    pub precision: Precision,
    pub mini: bool,
    pub parts: usize,
}

impl WriterPlan {
    pub fn new(mini: bool, parts: usize, layout: GqaBmsKvLayout, precision: Precision) -> Result<Self> {
        Ok(Self { geometry: BmsGeometry::new(mini, parts, layout)?, layout, precision, mini, parts })
    }

    pub fn name(self) -> String {
        format!("{}_kv_pack_{}_{}_v2{}", if self.mini { "inkling2_mini" } else { "inkling2" },
            self.layout.program_tag(), match self.precision { Precision::F32 => "f32", Precision::Bf16 => "bf16" },
            if self.parts == 2 { "_tp2" } else { "" })
    }

    fn pointers() -> Vec<&'static str> {
        PREFIX.iter().chain(cuteafd_core::KV_BMS_WRITER_POINTERS).copied().collect()
    }

    fn validate_spec(self, spec: &ProgramSpec) -> Result<()> {
        self.geometry.validate(self.layout, &spec.geometry)?;
        let g = &spec.geometry;
        ensure!(spec.name == self.name() && spec.capacity_rows == 4096
            && spec.pointers.iter().map(String::as_str).eq(Self::pointers())
            && spec.scalar_kinds == b"ill" && spec.scratch.is_empty()
            && g["heads"] == self.geometry.kv_heads && g["dim"] == 128
            && g["cache_abi"] == 2 && g["scale_offset"] == 0 && g["max_rows"] == 4096
            && g["input_dtype"] == match self.precision { Precision::F32 => "torch.float32", Precision::Bf16 => "torch.bfloat16" },
            "Inkling BMS writer ABI differs");
        Ok(())
    }

    /// Exact live input/owner extents and native BF16-element strides for one
    /// layer's buffer views. On decode launch_rows is not dereferenced.
    pub fn extents(self, staging: BmsStaging, rows: usize, pages: usize, prefill: bool) -> Result<WriterExtents> {
        ensure!(staging.channels == self.geometry.channels && staging.layers == 8 && staging.slots > 0,
            "Inkling BMS writer staging geometry differs");
        ensure!((1..=if prefill {4096} else {64}).contains(&rows) && pages > 0 && pages <= i32::MAX as usize,
            "Inkling BMS writer extent outside capacity");
        let slot_bytes = staging.slot_bytes()?;
        let layer_bytes = staging.layer_bytes()?;
        let stage = (staging.slots-1).checked_mul(slot_bytes).and_then(|v| v.checked_add(layer_bytes))
            .context("Inkling BMS writer staging extent overflow")?;
        let strides = [i64::try_from(slot_bytes/2)?, if prefill {i64::try_from(staging.channels)?} else {0}];
        ensure!(strides.iter().all(|s| s % 8 == 0), "Inkling BMS strides are not BF16 multiples of 8");
        Ok(WriterExtents {
            input: rows*self.geometry.kv_heads*128*self.precision.bytes(),
            cache: pages.checked_mul(self.geometry.page.stride()).context("Inkling BMS cache extent overflow")?,
            staging: stage, launch: if prefill {rows*staging.channels*2} else {0}, strides,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriterExtents {
    pub input: usize,
    pub cache: usize,
    pub staging: usize,
    pub launch: usize,
    pub strides: [i64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct WriteBatch {
    pub rows: usize,
    pub pages: usize,
    pub k: Buffer,
    pub v: Buffer,
    pub slots: Buffer,
    pub cache: Buffer,
    /// View starts at this global layer of request slot zero, not at the
    /// complete staging arena's beginning (except its first global layer).
    pub staging: Buffer,
    pub staging_slots: Buffer,
    pub launch_rows: Buffer,
}

pub struct Writer<'a> {
    plan: WriterPlan,
    program: Program<'a>,
}

impl<'a> Writer<'a> {
    pub fn load(programs: &'a Programs<'a>, plan: WriterPlan) -> Result<Self> {
        let program = programs.program(&plan.name(), &WriterPlan::pointers())?;
        plan.validate_spec(program.spec())?;
        Ok(Self { plan, program })
    }

    /// Write the K1 open records and corresponding BF16 staged rows from
    /// native post-conv/clip/V-norm K/V. This never seals a page.
    ///
    /// # Safety
    /// Every buffer is live on the program's device until stream drain; the
    /// owner orders readers/writers and supplies in-range physical slots,
    /// valid staging slots (-1 sentinel only in prefill), and a schedule
    /// with at most one physical page per nonnegative staging slot. The host
    /// clamps decode/verify to a page end and seals only committed rows.
    pub unsafe fn launch(&self, batch: WriteBatch, staging: BmsStaging, prefill: bool, stream: *mut c_void) -> Result<()> {
        let e = self.plan.extents(staging,batch.rows,batch.pages,prefill)?;
        let mut buffers = vec![(batch.k,e.input,16), (batch.v,e.input,16), (batch.slots,batch.rows*8,8),
            (batch.cache,e.cache,16), (batch.staging,e.staging,16), (batch.staging_slots,batch.rows*4,4)];
        let mut writers = vec![batch.cache,batch.staging];
        if prefill {
            buffers.push((batch.launch_rows,e.launch,16));
            writers.push(batch.launch_rows);
        }
        validate_buffers(&buffers,&writers)?;
        // SAFETY: the caller guarantees device table contents/lifetime and
        // ordering. The extents, device, alignment, writer aliasing and
        // scalar ABI have been checked. Native launch stride 0 skips rows.
        unsafe { self.program.launch(&[batch.k.ptr,batch.v.ptr,batch.slots.ptr,batch.cache.ptr,
            batch.staging.ptr,batch.staging_slots.ptr,batch.launch_rows.ptr],
            &[Scalar::I32(batch.rows as i32), Scalar::I64(e.strides[0]), Scalar::I64(e.strides[1])],stream) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling_bms_writer_contracts_and_exact_extents() -> Result<()> {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../cuteafd-loader/tests/fixtures/inkling2_bms_records.json"))?;
        let mut count = 0;
        for e in manifest["programs"].as_array().unwrap().iter().filter(|e| e["op"] == "kv_pack") {
            let name = e["name"].as_str().unwrap();
            let mini = name.starts_with("inkling2_mini_");
            let parts = if name.ends_with("_tp2") {2} else {1};
            let layout = if e["geometry"]["kv_format"] == "i4m" {GqaBmsKvLayout::I4m} else {GqaBmsKvLayout::I8I4m};
            let precision = if name.contains("_f32_") {Precision::F32} else {Precision::Bf16};
            let plan = WriterPlan::new(mini,parts,layout,precision)?;
            let mut spec = ProgramSpec {
                name: name.into(), pointers: e["pointers"].as_array().unwrap().iter()
                    .map(|p| p["name"].as_str().unwrap().into()).collect(),
                scalar_kinds: e["scalars"].as_array().unwrap().iter()
                    .map(|s| if s["type"] == "int32" {b'i'} else {b'l'}).collect(),
                capacity_rows: e["capacity_rows"].as_u64().unwrap() as u32,
                scratch: serde_json::from_value(e["scratch_bytes_at_capacity"].clone())?,
                geometry: e["geometry"].clone(),
            };
            plan.validate_spec(&spec)?;
            spec.scalar_kinds[2] = b'i';
            assert!(plan.validate_spec(&spec).is_err());
            let staging = BmsStaging::new(3,8,plan.geometry.channels,64)?;
            let pre = plan.extents(staging,4096,97,true)?;
            assert_eq!(pre.cache,97*plan.geometry.page.stride());
            assert_eq!(pre.staging,2*staging.slot_bytes()?+staging.layer_bytes()?);
            assert_eq!(pre.launch,4096*plan.geometry.channels*2);
            assert_eq!(pre.strides,[i64::try_from(staging.slot_bytes()?/2)?,plan.geometry.channels as i64]);
            let replay = plan.extents(staging,64,97,false)?;
            assert_eq!(replay.launch,0);
            assert_eq!(replay.strides[1],0);
            assert!(plan.extents(staging,65,97,false).is_err());
            count += 1;
        }
        assert_eq!(count,12);
        Ok(())
    }
}
