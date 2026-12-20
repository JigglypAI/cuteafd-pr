//! RTX K4 bank gate using the same Ling L1b oracle as the Spark owner.

use super::*;
use crate::shared::experts::ling_hw::{self, Mode, ROW_BYTES, TOPK};
use crate::shared::memory::device::Stream;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_ling3::{plan::experts::ling::ling_bank_recipe, plan::experts::ling::LingHome};

#[test]
#[ignore = "requires an SM120 GPU (CUTEAFD_LING_DEVICE), CUTEAFD_NATIVE_LIB, CUTEAFD_LING_K4_SNAPSHOT \
    (Ling-3.2-flash-EXL3-K4), CUTEAFD_LING_PROGRAMS (PROGRAMS.json beside ling3/rtx/kit.json) and \
    CUTEAFD_LING_ORACLE (scripts/dev/ling505_owner_oracle.py); CUTEAFD_LING_REPORT collects JSON"]
fn ling_exl3_rtx_linked_bank_boundaries() -> Result<()> {
    let snapshot = ling_hw::env_path("CUTEAFD_LING_K4_SNAPSHOT")?;
    let programs = ling_hw::env_path("CUTEAFD_LING_PROGRAMS")?;
    let oracle = ling_hw::Oracle::open(&ling_hw::env_path("CUTEAFD_LING_ORACLE")?)?;
    let id: i32 = ling_hw::env("CUTEAFD_LING_DEVICE")?.parse()?;
    let world: usize = ling_hw::env("CUTEAFD_LING_WORLD")?.parse()?;
    let rank: usize = ling_hw::env("CUTEAFD_LING_RANK")?.parse()?;
    let geometry = cuteafd_core::ExpertGeometry::ling3("once0-v1").map_err(anyhow::Error::msg)?;
    cuteafd_core::set_expert_geometry(geometry).map_err(|g| anyhow::anyhow!("process geometry already {g:?}"))?;
    // SAFETY: this opt-in test loads only the operator-selected native library.
    let library = unsafe { NativeLibrary::load(ling_hw::env("CUTEAFD_NATIVE_LIB")?)? };
    library.cuda_set_device(id)?;
    let device = Device { library: &library, id };
    let baseline = ling_hw::Baseline::take(&library, id)?;
    let cfg = ling_hw::config(&snapshot)?;
    let other = ling_hw::other_layers(&cfg);
    let recipe = ling_bank_recipe(&cfg, LingRoutedFormat::Exl3K45Mul1, LingHome { world, layers: &ling_hw::LAYERS },
        LingHome { world: 1, layers: &other })?;
    let banks = recipe.ranks(LingRoutedRole::Rtx).get(rank).context("rank outside world")?;
    let store = LingBankStore::open(&programs, LingRoutedRole::Rtx, banks)?;
    let kit = store.kit().digest().to_owned();
    let catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
    {
        let budget = library.cuda_allocatable_memory_info()?.0;
        // SAFETY: the kit is the operator-selected release share.
        let code = unsafe { LingExl3Code::load_rank(device, &store, banks, world, rank)? };
        let mut whole = LingExl3::load(code, &catalog, budget)?;
        ensure!(whole.layers() == ling_hw::LAYERS, "owner layers {:?}", whole.layers());
        let stream = Stream::new(device)?;
        let input = Allocation::new(device, ROWS * ROW_BYTES, Tag::workspace("test/ling-input"))?;
        let ids = Allocation::new(device, ROWS * TOPK * 4, Tag::workspace("test/ling-ids"))?;
        let weights = Allocation::new(device, ROWS * TOPK * 4, Tag::workspace("test/ling-weights"))?;
        let routes = Routes { ids: ids.buffer.ptr, weights: weights.buffer.ptr };
        let stage = |rows: &ling_hw::Rows, first: usize, n: usize| -> Result<()> {
            library.copy_h2d(input.buffer, rows.x(first, n))?;
            library.copy_h2d(ids.buffer, &rows.ids_bytes(first, n))?;
            library.copy_h2d(weights.buffer, &rows.weight_bytes(first, n))
        };
        // First use of each class package, outside any capture.
        stage(&oracle.rows(63)?, 0, ROWS)?;
        // SAFETY: ROWS initialized rows of a once0 layer; the stream is idle.
        unsafe { whole.prime(ExpertInput::Bf16(input.buffer.ptr), routes, stream.raw)? };
        let poison = vec![0xffu8; ROWS * ROW_BYTES];
        for (index, layer) in ling_hw::LAYERS.into_iter().enumerate() {
            let rows = oracle.rows(layer)?;
            let slice = banks.layer(layer).context("bank")?.slice;
            let mut run = |first: usize, n: usize, mode: Mode| -> Result<Vec<u8>> {
                stage(&rows, first, n)?;
                library.copy_h2d(whole.output.buffer, &poison[..n * ROW_BYTES])?;
                let operands = (ExpertInput::Bf16(input.buffer.ptr), routes);
                match mode {
                    // SAFETY: staged operands stay unchanged until the drain below.
                    Mode::Eager => unsafe {
                        whole.enqueue(layer, n, operands.0, operands.1, stream.raw, &mut || {})?;
                    },
                    Mode::Graph => unsafe {
                        library.cuda_graph_begin_capture(stream.raw)?;
                        let launched = whole.run(index, n, operands.0, operands.1, stream.raw);
                        let exec = library.cuda_graph_end_capture_for_test(stream.raw)?;
                        launched?;
                        library.copy_h2d(whole.output.buffer, &poison[..n * ROW_BYTES])?;
                        let replay = library.cuda_graph_launch(exec, stream.raw).and_then(|_| stream.drain());
                        library.cuda_graph_exec_destroy(exec)?;
                        replay?;
                    },
                }
                stream.drain()?;
                let mut out = vec![0u8; n * ROW_BYTES];
                stream.copy_d2h(&mut out, whole.output.buffer)?;
                Ok(out)
            };
            let reference = format!("exl3/{layer}/w{}r{}", slice.width, slice.first / slice.width);
            ling_hw::bank_boundaries(&oracle, &reference, &kit, world, rank, layer, ROWS, None, &mut run)?;
        }
        baseline.sample_live();
        stream.destroy()?;
    }
    drop(catalog);
    drop(store);
    let teardown = baseline.teardown(&library)?;
    ling_hw::report(&serde_json::json!({"gate": "ling912-rtx", "world": world, "rank": rank, "teardown": teardown}))
}
