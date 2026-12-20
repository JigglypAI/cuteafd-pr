//! Target DSA BMS writers and sparse readers from the standalone NemoChonk exporter.
//! Native MTP uses a separate cache and is outside this package.
mod decode;
pub use decode::TargetDecode;

use super::state::DsaPageLayout;
use crate::shared::{
    bms_kernels::{bind_seals, SealOwner, SealPrograms},
    memory::device::Device,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    nemochonk::{
        bms::{bms_writer_names, bms_writer_suffix, BMS_OPEN_POINTERS},
        NemoChonkKvFormat, NemoChonkMqaDescriptor, NemoChonkMqaMode, NemoChonkSelectionMode,
        NemoChonkSparseMqa, DECODE_ROWS, FAMILY, INDEX_TOPK, MQA_HEAD_DIM, MQA_KV_HEADS,
        PAGE_SIZE, PREFILL_ROWS,
    },
    programs::{BoundProgram, Programs},
};

/// Private target package. Serving still refuses integer DSA layouts.
pub struct WriterPackage<'a> {
    pub open: BoundProgram<'a>,
    pub seals: SealPrograms<'a>,
}

impl<'a> WriterPackage<'a> {
    /// Startup failure is terminal. Discard Programs with the mount, since
    /// successfully loaded seal modules may survive a later open-writer failure.
    pub fn bind(device: Device<'a>, programs: &Programs<'a>, pages: &DsaPageLayout) -> Result<Self> {
        ensure!(
            std::ptr::eq(device.library, programs.library()),
            "NemoChonk BMS device library mismatch"
        );
        let layout = pages
            .kv_layout()
            .bms_layout()
            .context("NemoChonk BMS writer requires a BMS layout")?;
        ensure!(
            !layout.rotated(),
            "NemoChonk BMS writer requires unrotated projections"
        );
        let owner = SealOwner::Rows {
            layout,
            kv_heads: MQA_KV_HEADS,
            k_dim: MQA_HEAD_DIM,
            v_dim: MQA_HEAD_DIM,
        };
        ensure!(
            pages.kv_page_bytes() == owner.geometry().page.stride(),
            "NemoChonk BMS owner stride differs from writer"
        );
        let names = bms_writer_names(layout);
        // Check the entire package before the shared binder loads either seal.
        for name in &names {
            let spec = programs.spec(name)?;
            ensure!(
                spec.name == *name
                    && spec.capacity_rows as usize == PREFILL_ROWS
                    && spec.scratch.is_empty()
                    && !spec.geometry["live_rows"].as_bool().unwrap_or(false),
                "{name}: invalid NemoChonk BMS writer spec"
            );
        }
        let open = programs.spec(&names[0])?;
        ensure!(
            open.pointers
                .iter()
                .map(String::as_str)
                .eq(BMS_OPEN_POINTERS.iter().copied())
                && open.scalar_kinds == b"lli"
                && owner.geometry().matches(&open.geometry, "open_pack"),
            "{}: invalid NemoChonk BMS open writer ABI",
            open.name
        );
        let seals = bind_seals(device, programs, FAMILY, &bms_writer_suffix(layout), owner)?;
        let open = device.run(|| programs.bound(&names[0], BMS_OPEN_POINTERS))?;
        Ok(Self { open, seals })
    }
}

/// DSA owns whole blocks even under TP2. Target attention always reads the
/// full head count, unlike projection kernels and the optional draft stage.
pub fn bind_target_reader<'a>(
    device: Device<'a>,
    programs: &'a Programs<'a>,
    pages: &DsaPageLayout,
    mode: NemoChonkMqaMode,
    live: bool,
) -> Result<NemoChonkSparseMqa<'a>> {
    use cuteafd_core::GqaRowServingLayout;
    ensure!(
        std::ptr::eq(device.library, programs.library()),
        "NemoChonk BMS reader device library mismatch"
    );
    let format = match pages.kv_layout() {
        GqaRowServingLayout::I4m => NemoChonkKvFormat::I4m,
        GqaRowServingLayout::I8I4m => NemoChonkKvFormat::I8I4m,
        other => anyhow::bail!("unsupported NemoChonk BMS reader layout {other:?}"),
    };
    ensure!(
        pages.kv_page_bytes() == format.page_bytes(PAGE_SIZE)?,
        "NemoChonk BMS reader page stride differs from target"
    );
    let desc = NemoChonkMqaDescriptor::new(pages.target_q_heads, format, PAGE_SIZE, INDEX_TOPK)?;
    let rows = match mode {
        NemoChonkMqaMode::Decode => DECODE_ROWS,
        NemoChonkMqaMode::Prefill => PREFILL_ROWS,
    };
    device.run(|| Ok(NemoChonkSparseMqa::bind(
        programs, desc, mode, NemoChonkSelectionMode::Sparse, rows, live,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::GqaRowServingLayout::{I4m, I8I4m};

    #[cfg(target_os = "linux")]
    #[test]
    fn bms_writer_package_checks_manifest_and_native_scalars() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use serde_json::{json, Value};

        let cfg = crate::families::nemochonk::options::tests::nano_config();
        // --bms-writers-only, SM120/SM121 program records excluding entry and object_sha256.
        let entries: Vec<Value> = serde_json::from_str(include_str!("bms/writers.json"))?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let attach = |entries: &[Value]| {
            library
                .programs()?
                .with_manifest_value(json!({"programs": entries}))
        };
        for format in [I4m, I8I4m] {
            let pages = DsaPageLayout::new(&cfg, 1, 2, format, 3)?;
            fixture.register_programs(&library, &entries)?;
            let names = bms_writer_names(format.bms_layout().unwrap());
            let programs = attach(&entries)?;
            fixture.record_program_loads(&library)?;
            let plain = DsaPageLayout::new(&cfg, 1, 2, cuteafd_core::GqaRowServingLayout::I8, 3)?;
            assert!(WriterPackage::bind(device, &programs, &plain).is_err());
            let package = WriterPackage::bind(device, &programs, &pages)?;
            assert_eq!(package.open.spec().name, names[0]);
            assert_eq!(package.seals.staging.spec().name, names[1]);
            assert_eq!(package.seals.from_rows.spec().name, names[2]);
            assert_eq!(
                fixture.loaded_programs(&library, &entries)?,
                names.iter().cloned().collect()
            );

            let plain_stride = package.seals.owner.geometry().page.record * cuteafd_core::KV_BMS_SEAL_ROWS;
            let reject = |native: &[Value], manifest: &[Value], name: &str, reason: &str| -> Result<()> {
                fixture.register_programs(&library, native)?;
                let programs = attach(manifest)?;
                fixture.record_program_loads(&library)?;
                assert!(
                    WriterPackage::bind(device, &programs, &pages).is_err(),
                    "{name} {reason}"
                );
                assert!(fixture.loaded_programs(&library, native)?.is_empty());
                Ok(())
            };
            for name in &names {
                let index = entries.iter().position(|e| e["name"] == *name).unwrap();
                let mut missing = entries.clone();
                missing.remove(index);
                reject(&missing, &missing, name, "missing export")?;
                // Scalar kinds on ProgramSpec come from the native table, independently
                // of the manifest's typed operands.
                let mut native = entries.clone();
                native[index]["scalars"][0]["type"] = json!("int32");
                reject(&native, &entries, name, "native scalar")?;
                for (path, value) in [
                    ("/geometry/page_stride_bytes", json!(plain_stride)),
                    ("/geometry/staging_channels", json!(0)),
                    ("/pointers/0/shape", json!("[rows,0]")),
                    ("/scalars/0/name", json!("rows")),
                    ("/capacity_rows", json!(PREFILL_ROWS - 1)),
                ] {
                    let mut bad = entries.clone();
                    *bad[index].pointer_mut(path).unwrap() = value;
                    reject(&entries, &bad, name, path)?;
                }
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires NEMOCHONK_BMS_MANIFEST from --all --bms-only"]
    fn bms_target_sparse_readers_match_compiled_pages() -> Result<()> {
        use crate::families::nemochonk::options::tests::{flash_config, nano_config};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use super::super::{
            execution::{encode_packed_page_tables, Tables},
            scheduler::PackedSegmentRef,
            layers::{check_dsa_indexer_reuse, validate_dsa_mode, DsaKv, DsaSegment},
            state::GdpStateLayout, workspace::{BmsSingleton, Workspace},
        };
        use std::rc::Rc;
        use crate::shared::{bms_seal::commit_seals, memory::device::Stream, prefix::view};
        use cuteafd_loader_nemochonk::families::nemochonk::{
            cache::GdpLayout, config::BlockMixer, workspace::{Phase, RankStep},
        };
        use NemoChonkMqaMode::{Decode, Prefill};
        use serde_json::{json, Value};

        let path = std::env::var("NEMOCHONK_BMS_MANIFEST")?;
        let manifest: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let entries = manifest["programs"].as_array().context("missing program list")?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        fixture.register_programs(&library, entries)?;
        let attach = |records: &[Value]| {
            library.programs()?.with_manifest_value(json!({"programs": records}))
        };
        let programs = attach(entries)?;
        fixture.configure_device_flags(&library, 0)?;
        let stream = Rc::new(Stream::new(device)?);
        let peer_stream = Rc::new(Stream::new(device)?);
        let mut check_failed_dispatch = true;
        for cfg in [nano_config(), flash_config()] {
            let gdp = GdpStateLayout::new(&cfg, 2, 2, 1, DECODE_ROWS, true)?;
            let step = RankStep {
                cfg: &cfg, gdp: GdpLayout::new(&cfg, 2)?, ranks: 2, has_dsa: true,
                context: 192, drafter: false,
            };
            let ws = Workspace::allocate(device, 1, "decode", &step, Phase::Decode, DECODE_ROWS)?;
            let unit = Workspace::allocate(device, 1, "unit.0", &step, Phase::Prefill, 192)?;
            let peer_ws = Workspace::allocate(device, 0, "decode", &step, Phase::Decode, DECODE_ROWS)?;
            // Two independent GDP slots, reversed and mapped to distinct KV pages.
            let tables = Tables::decode(&[(1, 127, &[1, 2], 1), (0, 63, &[0], 1)], 3, 3)?;
            assert_eq!(tables.dsa_slots, [191, 63]);
            assert_eq!(tables.table_width, 3);
            // SAFETY: this fixture device owns the workspace and stream through drain.
            unsafe {
                ws.reserve_uploads(&library, stream.raw)?;
                unit.reserve_uploads(&library, stream.raw)?;
                for (name, data) in tables.encoded() {
                    ws.upload(&library, name, &data, stream.raw)?;
                }
                peer_ws.reserve_uploads(&library, peer_stream.raw)?;
            }
            for format in [I4m, I8I4m] {
                let pages = DsaPageLayout::new(&cfg, 1, 2, format, 3)?;
                let writers = WriterPackage::bind(device, &programs, &pages)?;
                for (mode, live) in [(Decode, false), (Decode, true), (Prefill, false)] {
                    let reader = bind_target_reader(device, &programs, &pages, mode, live)?;
                    assert_eq!(reader.layout.num_q_heads, cfg.n_heads);
                    assert_eq!(reader.layout.kv_format.bms(), format.bms_layout());
                    assert_eq!(reader.layout.page_bytes, writers.seals.owner.geometry().page.stride());
                }
                assert!(bind_target_reader(device, &programs, &pages, Prefill, true).is_err());

                let bank = Rc::new(pages.allocate(1, device, &gdp)?);
                let decode = TargetDecode::bind(bank.clone(), stream.clone(), &cfg, &programs, 1, 2)?;
                assert!(TargetDecode::bind(bank.clone(), stream.clone(), &cfg, &programs, 0, 2).is_err());
                let peer_pages = DsaPageLayout::new(&cfg, 0, 2, format, 3)?;
                let peer_bank = Rc::new(peer_pages.allocate(0, device, &gdp)?);
                let peer = TargetDecode::bind(peer_bank.clone(), peer_stream.clone(), &cfg, &programs, 0, 2)?;
                let mut seals = commit_seals(1, &[1, 2], PAGE_SIZE, 127, 128)?;
                seals.extend(commit_seals(0, &[0], PAGE_SIZE, 63, 64)?);
                let open = bank.open.as_ref().unwrap();
                let (ord, block) = pages.owned_kv_blocks().enumerate().last().unwrap();
                let BlockMixer::Dsa { indexer_source_block, .. } = cfg.blocks[block].mixer
                    else { unreachable!() };
                if check_failed_dispatch {
                    // Permit only the writer, with one actual store to its KV pool.
                    // The fixture rejects the reader until launches are enabled.
                    let writer = entries.iter().position(|e| e["name"] == writers.open.spec().name)
                        .context("missing open writer")?;
                    fixture.fill_on_launch(&library, writer, 2, 1)?;
                    fixture.record_program_launches(&library)?;
                    let damaged = Rc::new(pages.allocate(1, device, &gdp)?);
                    let failed = TargetDecode::bind(damaged.clone(), stream.clone(), &cfg, &programs, 1, 2)?;
                    ws.set_last_indexer_block(indexer_source_block);
                    // SAFETY: only the writer stores one float into an owned fixture
                    // allocation. All buffers remain live through both drains.
                    unsafe {
                        assert!(failed.launch(&ws, block, 2, 3, &[]).is_err());
                        stream.drain()?;
                        assert!(damaged.open.as_ref().unwrap().failed.get());
                        // A failed seal on the first stream must also retire
                        // the yet-unsubmitted peer. Only the writer is enabled.
                        let first = Rc::new(peer_pages.allocate(0, device, &gdp)?);
                        let second = Rc::new(pages.allocate(1, device, &gdp)?);
                        let a = TargetDecode::bind(first.clone(), peer_stream.clone(), &cfg, &programs, 0, 2)?;
                        let b = TargetDecode::bind(second.clone(), stream.clone(), &cfg, &programs, 1, 2)?;
                        assert!(TargetDecode::commit(&[(&a, &peer_ws), (&b, &ws)], &seals).is_err());
                        peer_stream.drain()?;
                        assert!(first.open.as_ref().unwrap().failed.get());
                        assert!(second.open.as_ref().unwrap().failed.get());
                        fixture.accept_program_launches(&library)?;
                        assert!(failed.launch(&ws, block, 2, 3, &[]).is_err());
                        stream.drain()?;
                    }
                    let calls = fixture.program_launches(&library)?;
                    assert_eq!(calls.len(), 1);
                    assert_eq!(calls[0].index as usize, writer);
                    assert!(TargetDecode::bind(damaged.clone(), stream.clone(), &cfg, &programs, 1, 2).is_err());
                    check_failed_dispatch = false;
                }
                let owner = decode.batch(indexer_source_block, tables.rows(), tables.table_width)?;
                assert_eq!(owner.indexer_cache.unwrap().ptr, bank.indexer_layer(indexer_source_block)?.ptr);
                let batch = decode.batch(block, tables.rows(), tables.table_width)?;
                assert_eq!(batch.indexer_cache.is_some(), indexer_source_block == block);
                validate_dsa_mode(Decode, batch, tables.rows())?;
                assert!(validate_dsa_mode(Prefill, batch, tables.rows()).is_err());
                let DsaKv::Bms(target) = batch.kv else { panic!("expected header-bearing target") };
                target.check_workspace(&ws, stream.raw)?;
                let tail = bank.page_copy_views(2, 1)?;
                let base = tail[ord * 2].ptr as usize - 2 * pages.kv_page_bytes();
                fixture.record_program_launches(&library)?;
                ws.reset_step_state();
                // SAFETY: the same rank streams order each new table after
                // the previous commit, including the injected failure above.
                unsafe {
                    for (plane, data) in tables.encoded() {
                        ws.upload(&library, plane, &data, stream.raw)?;
                        peer_ws.upload(&library, plane, &data, peer_stream.raw)?;
                    }
                }
                // SAFETY: the recording fixture only retains launch arguments.
                // Bank, workspace and stream remain live through drain.
                unsafe {
                    assert!(target.launch(&ws, block, tables.rows(), batch.table_width, &[]).is_err());
                    let owner = check_dsa_indexer_reuse(None, indexer_source_block, true, indexer_source_block)?;
                    ws.set_last_indexer_block(owner.unwrap());
                    target.launch(&ws, block, tables.rows(), batch.table_width, &[])?;
                }
                // Two rank-local banks and streams on one CPU fixture device.
                // SAFETY: both maps are reserved on the issuing streams and
                // live through drain. No fence separates attention and commit.
                unsafe { TargetDecode::commit(&[(&peer, &peer_ws), (target, &ws)], &seals)? };
                peer_stream.drain()?;
                stream.drain()?;
                let calls = fixture.program_launches(&library)?;
                assert_eq!(entries[calls[0].index as usize]["name"], writers.open.spec().name);
                assert_eq!(calls[0].ptrs[2], base);
                assert_eq!(calls[0].ptrs[3], open.slot(0)?.ptr as usize + ord * open.layout.layer_bytes()?);
                assert_eq!(calls[0].ptrs[4], ws.plane("dsa.slots")?.ptr as usize);
                assert_eq!(calls[0].ptrs[5], ws.plane("gdp.slots")?.ptr as usize);
                assert_eq!(calls[0].scalars, [(open.layout.slot_bytes()? / 2) as u64, 3, 2]);
                assert_eq!(calls[1].ptrs[1], base);
                assert_eq!(calls[1].scalars[..4], [2, 3, 2, 3]);
                assert_eq!(calls[1].ptrs[2], ws.plane("page_table")?.ptr as usize);
                assert_eq!(calls[1].ptrs[4], ws.plane("topk_indices")?.ptr as usize);
                let mut calls = calls[2..].iter();
                for (owner, workspace) in [(&peer_bank, &peer_ws), (&bank, &ws)] {
                    let list = workspace.plane("dsa.slots")?;
                    let mut bytes = [0u8; 16];
                    library.copy_d2h_quiescent(&mut bytes, view(list, 0, 16)?)?;
                    assert_eq!(bytes, [1i32, 0, 2, 0].map(i32::to_le_bytes).concat().as_slice());
                    for layer in owner.layout().owned_kv_blocks() {
                        let call = calls.next().context("missing staging seal")?;
                        let (kv, staging) = owner.bms_layer(layer)?;
                        let stride = owner.open.as_ref().unwrap().layout.slot_bytes()? / 2;
                        assert_eq!(entries[call.index as usize]["name"], writers.seals.staging.spec().name);
                        assert_eq!(call.ptrs, [staging.ptr as usize, kv.ptr as usize,
                            list.ptr as usize, list.ptr as usize + 8]);
                        assert_eq!(call.scalars, [stride as u64, 3, 2]);
                    }
                }
                assert!(calls.next().is_none());
                assert!(ws.require_dsa_mapping(2).is_err());
                let slots = tables.dsa_slots.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<_>>();
                // SAFETY: the next step reuses the same reservation on this stream.
                unsafe { ws.upload(&library, "dsa.slots", &slots, stream.raw)? };
                stream.drain()?;
                let mut restored = [0u8; 16];
                library.copy_d2h_quiescent(&mut restored, view(ws.plane("dsa.slots")?, 0, 16)?)?;
                assert_eq!(restored, [191i64, 63].map(i64::to_le_bytes).concat().as_slice());
                ws.require_dsa_mapping(2)?;

                // The writer sees concatenated physical slots. Each reader
                // sees its own 1D table and only its contiguous rows.
                let (table, offsets) = encode_packed_page_tables(&[(&[1, 2], 128), (&[0], 3)], 3)?;
                let members = [
                    PackedSegmentRef { slot: 1, start: 126, pages: &[1, 2], rows: 2, page_table_offset: offsets[0] },
                    PackedSegmentRef { slot: 0, start: 0, pages: &[0], rows: 3, page_table_offset: offsets[1] },
                ];
                let packed = Tables::prefill_packed(&members)?;
                assert_eq!(packed.dsa_slots, [190, 191, 0, 1, 2]);
                let plane = ws.plane("page_table")?;
                let segments = [
                    DsaSegment { first: 0, rows: 2, page_table: view(plane, 0, 8)?, table_width: 2 },
                    DsaSegment { first: 2, rows: 3, page_table: view(plane, 8, 4)?, table_width: 1 },
                ];
                fixture.record_program_launches(&library)?;
                unit.reset_step_state();
                target.check_workspace(&unit, stream.raw)?;
                // SAFETY: retained reserved workspaces on one fixture stream.
                // The native recorder captures operands without reading weights.
                unsafe {
                    let bytes = table.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>();
                    ws.upload(&library, "page_table", &bytes, stream.raw)?;
                    for (name, data) in packed.encoded() {
                        if !data.is_empty() {
                            unit.upload(&library, name, &data, stream.raw)?;
                        }
                    }
                    unit.set_last_indexer_block(indexer_source_block);
                    target.launch(&unit, block, 5, 0, &segments)?;
                    TargetDecode::commit(&[(target, &unit)], &seals[..1])?;
                }
                stream.drain()?;
                let calls = fixture.program_launches(&library)?;
                assert_eq!(calls.len(), 3 + pages.owned_kv_blocks().count());
                assert_eq!(calls[0].ptrs[4], unit.plane("dsa.slots")?.ptr as usize);
                assert_eq!(calls[0].scalars[2], 5);
                assert_eq!(calls[1].scalars[..4], [2, 3, 1, 2]);
                assert_eq!(calls[2].scalars[..4], [3, 3, 1, 1]);
                assert_eq!(calls[1].ptrs[2], plane.ptr as usize);
                assert_eq!(calls[2].ptrs[2], plane.ptr as usize + 8);
                assert_eq!(calls[2].ptrs[4], unit.plane("topk_indices")?.ptr as usize + 2 * INDEX_TOPK * 4);
                assert_eq!(calls[2].ptrs[6], calls[1].ptrs[6] + 2 * cfg.head_dim * cfg.n_heads * 2);
                assert_eq!(entries[calls[3].index as usize]["name"], writers.seals.staging.spec().name);
                assert!(unit.require_dsa_mapping(5).is_err());

                // Two complete interior pages in non-contiguous physical
                // order, followed by an open row. Record native dispatch
                // and inspect the actual ordered tables after drain.
                let pages = [2, 0, 1];
                let long = Tables::prefill(1, 0, &pages, 129)?;
                let mut interior = crate::shared::bms_seal::PrefillSealer::default();
                interior.member(1, &pages, PAGE_SIZE, 0..128, 129, 0)?;
                let mut mask = vec![-1; 129];
                mask[128] = 1;
                unit.reset_step_state();
                unit.bms_singleton.set(Some(BmsSingleton {
                    start: 0,
                    rows: 129,
                    call_end: 129,
                }));
                fixture.record_program_launches(&library)?;
                // SAFETY: the fixture retains both workspaces on the same
                // stream. No decode work or embedding overlaps this unit.
                unsafe {
                    for (name, data) in long.encoded() {
                        unit.upload(&library, name, &data, stream.raw)?;
                    }
                    unit.set_last_indexer_block(indexer_source_block);
                    assert!(target.launch(&unit, block, 129, 3, &[]).is_err());
                    target.prepare_interior(&unit, &ws, &interior, &mask)?;
                    assert!(ws.require_dsa_mapping(2).is_err());
                    target.launch(&unit, block, 129, 3, &[])?;
                }
                stream.drain()?;
                let calls = fixture.program_launches(&library)?;
                assert_eq!(calls.len(), 3);
                assert_eq!(entries[calls[0].index as usize]["name"], writers.open.spec().name);
                assert_eq!(calls[0].ptrs[5], unit.plane("tokens")?.ptr as usize);
                assert_eq!(entries[calls[1].index as usize]["name"], writers.seals.from_rows.spec().name);
                let list = ws.plane("dsa.slots")?;
                assert_eq!(calls[1].ptrs, [calls[2].ptrs[6], base, list.ptr as usize, list.ptr as usize + 8]);
                assert_eq!(calls[1].scalars, [3, 2]);
                assert_eq!(calls[2].scalars[..4], [129, 3, 1, 3]);
                let mut bytes = [0u8; 16];
                library.copy_d2h_quiescent(&mut bytes, view(list, 0, 16)?)?;
                assert_eq!(bytes, [0i32, 64, 2, 0].map(i32::to_le_bytes).concat().as_slice());
                let mut actual = vec![0u8; mask.len() * 4];
                library.copy_d2h_quiescent(&mut actual, view(unit.plane("tokens")?, 0, mask.len() * 4)?)?;
                assert_eq!(actual, mask.into_iter().flat_map(i32::to_le_bytes).collect::<Vec<_>>());
                unit.reset_step_state();
                assert!(unit.interior.borrow().is_none());
                assert!(unit.bms_singleton.get().is_none());
                target.retire();
                assert!(decode.batch(block, 2, 3).is_err());
                assert!(TargetDecode::bind(bank.clone(), stream.clone(), &cfg, &programs, 1, 2).is_err());
            }
        }
        let pages = DsaPageLayout::new(&nano_config(), 0, 1, I4m, 3)?;
        let index = entries.iter().position(|e| e["name"] == "nemochonk_sparse_mqa_i4m_decode_h16_m64")
            .context("missing Nano i4m decode")?;
        for (path, value) in [
            ("/geometry/page_bytes", json!(288 * PAGE_SIZE)),
            ("/pointers/1/shape", json!("[num_cache_pages,64,288]")),
            ("/scalars/1/type", json!("int32")),
        ] {
            let mut bad = entries.clone();
            *bad[index].pointer_mut(path).unwrap() = value;
            let invalid = attach(&bad)?;
            fixture.record_program_loads(&library)?;
            assert!(bind_target_reader(device, &invalid, &pages, Decode, false).is_err(), "{path}");
            assert!(fixture.loaded_programs(&library, entries)?.is_empty());
        }
        Ok(())
    }
}
