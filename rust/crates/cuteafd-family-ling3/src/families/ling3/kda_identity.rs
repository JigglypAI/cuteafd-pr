//! Projected recurrence identity only, using the pinned SparkInfer Ling oracle generator.
//! In the CUDA dev image, from third_party/sparkinfer, export to CUTEAFD_LING_KDA_INPUTS:
//! ```python
//! import os, torch
//! from safetensors.torch import save_file
//! from tests.integration.test_cuteafd_ling3_kda_mla_gpu import _make_kda_inputs
//! for h in (64, 32):
//!     x = _make_kda_inputs(h, 128, 50310 + h)
//!     y = _make_kda_inputs(h, 128, 50311 + h)
//!     for key in ("init_state", "init_conv"):
//!         x[key] = torch.cat([x[key], y[key]])
//!     save_file(x, os.path.join(os.environ["CUTEAFD_LING_KDA_INPUTS"], f"{h}.safetensors"))
//! ```
use super::{launch_kda_members, projected_kda::{Batch, ProjectedKda, StateDtype, Weights}, Buffer, NativeLibrary};
use super::super::execution::Tables;
use crate::shared::{memory::{device::{Allocation, Device, Stream}, Tag}, prefill_pipeline::UnitSegment};
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType::{Bf16, F32};
use std::{env, path::PathBuf};

#[test]
#[ignore = "requires CUDA, CUTEAFD_NATIVE_LIB, CUTEAFD_PROGRAM_MANIFEST and CUTEAFD_LING_KDA_INPUTS"]
fn packed_kda_matches_independent_singletons_on_gpu() -> Result<()> {
    let root = PathBuf::from(env::var("CUTEAFD_LING_KDA_INPUTS")?);
    let manifest = PathBuf::from(env::var("CUTEAFD_PROGRAM_MANIFEST")?);
    let geometry = cuteafd_core::ExpertGeometry::ling3("once0-v1").map_err(anyhow::Error::msg)?;
    // SAFETY: the selected slot library outlives all programs and allocations.
    let library = unsafe { NativeLibrary::load_for_experts(env::var("CUTEAFD_NATIVE_LIB")?, geometry)? };
    let device = Device { library: &library, id: 0 };
    library.cuda_set_device(device.id)?;
    let programs = library.programs()?.with_manifest(&manifest)?;
    let stream = Stream::new(device)?;
    for heads in [64, 32] {
        let name = ProjectedKda::ling3_program_name(heads, 4096, StateDtype::Float32, false)?;
        let kda = ProjectedKda::bind(&programs, &name)?;
        let path = root.join(format!("{heads}.safetensors"));
        let metadata = cuteafd_loader_io::read_safetensors_metadata(&path)?;
        let data = std::fs::read(&path)?;
        let d = kda.layout.width();
        // Cross the former 64-row switch and put the second member at an odd offset.
        let members = [(1, 0..63), (0, 63..128)];
        let run = |selected: &[(usize, std::ops::Range<usize>)]| -> Result<[Vec<u8>; 3]> {
            let packed = selected.len() > 1;
            let start = selected[0].1.start;
            let rows = selected.last().unwrap().1.end - start;
            let mut owners = Vec::new();
            let mut allocate = |bytes, initial: Option<&[u8]>| -> Result<Buffer> {
                let owner = Allocation::new(device, bytes, Tag::workspace("test/ling-kda"))?;
                let buffer = owner.buffer;
                if let Some(src) = initial { library.copy_h2d(buffer, src)?; }
                owners.push(owner);
                Ok(buffer)
            };
            // Singleton inputs are independently uploaded from host rows, without kda_member.
            let mut tensor = |key: &str, dtype, shape: &[usize], by_row: bool| -> Result<Buffer> {
                let t = metadata.iter().find(|t| t.name == key).with_context(|| format!("missing {key}"))?;
                let bytes = shape.iter().product::<usize>() * if dtype == F32 { 4 } else { 2 };
                ensure!(t.dtype == dtype && t.shape == shape && t.byte_length == bytes as u64, "invalid {key}");
                let offset = t.byte_offset as usize;
                let mut src = &data[offset..offset + bytes];
                if by_row { src = &src[start * (bytes / 128)..(start + rows) * (bytes / 128)]; }
                allocate(src.len(), Some(src))
            };
            let weights = Weights { convolution: tensor("conv_w", F32, &[3*d, 4], false)?,
                a_log: tensor("a_log", F32, &[heads], false)?, dt_bias: tensor("dt_bias", F32, &[d], false)?,
                norm: tensor("o_norm", Bf16, &[128], false)? };
            let mut segments = Vec::new();
            let mut sequences = Vec::new();
            let pages = [[1, 2], [3, 4]];
            for (slot, range) in selected {
                sequences.push((*slot, 1, pages[*slot].as_slice(), range.len()));
                segments.push(UnitSegment { sequence: *slot, rows: range.start-start..range.end-start,
                    tokens: 1..1+range.len(), prompt_end: true, snapshot: false, head: false });
            }
            let tables = Tables::build(&sequences)?.encoded(packed);
            // Verify the safety precondition before handing device indices to the kernel.
            for (i, (slot, _)) in selected.iter().enumerate() {
                for row in segments[i].rows.clone() {
                    ensure!(tables[0].1[row*4..row*4+4] == (*slot as i32).to_le_bytes()
                        && tables[1].1[row*4..row*4+4] == [0; 4], "invalid KDA indices at row {row}");
                }
            }
            let batch = Batch { rows, state_slots: 2, sequences: selected.len(), speculative: false,
                q: tensor("q", Bf16, &[128,d], true)?, k: tensor("k", Bf16, &[128,d], true)?,
                v: tensor("v", Bf16, &[128,d], true)?, decay: tensor("decay", Bf16, &[128,d], true)?,
                gate: tensor("gate", Bf16, &[128,d], true)?, beta: tensor("beta", Bf16, &[128,heads], true)?,
                state: tensor("init_state", F32, &[2,heads,128,128], false)?,
                conv_state: tensor("init_conv", Bf16, &[2,3,3*d], false)?,
                // Different initial bytes reveal skipped output writes.
                output: tensor(if packed { "q" } else { "v" }, Bf16, &[128,d], true)?,
                slots: allocate(rows*4, Some(&tables[0].1))?, first: allocate(rows*4, Some(&tables[1].1))?,
                replay: allocate(kda.layout.replay_bytes(), None)?, scratch: allocate(kda.layout.scratch, None)? };
            // SAFETY: the contiguous selected rows cover distinct slots in a two-slot bank.
            // All allocations survive the drain, including on a partial launch failure.
            let launched: Result<()> = unsafe {
                if packed { launch_kda_members(&kda, weights, batch, &segments, stream.raw) }
                else { kda.launch(weights, batch, stream.raw).map_err(Into::into) }
            };
            stream.drain_or_abort("Ling packed KDA identity");
            launched?;
            let read = |buffer: Buffer| -> Result<Vec<u8>> {
                let mut bytes = vec![0; buffer.bytes];
                stream.copy_d2h(&mut bytes, buffer)?;
                Ok(bytes)
            };
            Ok([read(batch.output)?, read(batch.state)?, read(batch.conv_state)?])
        };
        let packed = run(&members)?;
        for member @ (slot, range) in &members {
            let single = run(std::slice::from_ref(member))?;
            for (i, plane) in ["output", "state", "conv_state"].into_iter().enumerate() {
                let (offset, len) = if i == 0 { (range.start*2*d, range.len()*2*d) }
                    else { (slot * packed[i].len()/2, packed[i].len()/2) };
                let reference = if i == 0 { 0 } else { offset };
                ensure!(packed[i][offset..offset+len] == single[i][reference..reference+len],
                    "{name} slot {slot} differs in {plane}");
            }
        }
    }
    Ok(())
}
