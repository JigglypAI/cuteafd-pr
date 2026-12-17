//! V4.1's dense EXL3 matrices on an SM120: which rows a decoded row depends on, and what a step leaves behind.
//!
//! Needs `CUTEAFD_NATIVE_LIBRARY` and `CUTEAFD_PROGRAM_MANIFEST` (or an installed image):
//! `cargo test -p cuteafd-family-deepseek-v41 --lib v41_core_matrix::card_tests -- --ignored --nocapture --test-threads 1`
use super::*;
use crate::families::deepseek_v41::v41_trellis_core::open_programs;
use crate::shared::memory::TEST;
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};

/// `[k, n, bits, side, f32]` of every matrix with a fused decode program.
const SHAPES: [(usize, usize, usize, usize, bool); 25] = [
    (5120, 129280, 6, 1, true), (5120, 64640, 6, 1, true), (1280, 4096, 6, 1, false), (5120, 1280, 5, 1, false),
    (5120, 512, 5, 1, false), (1280, 32768, 5, 1, false), (8192, 5120, 5, 1, false), (5120, 2304, 5, 1, false),
    (5120, 1152, 5, 1, false), (2304, 5120, 5, 1, false), (1152, 5120, 5, 2, false), (15360, 5120, 4, 1, false),
    (5120, 1280, 4, 1, false), (5120, 512, 4, 1, false), (1280, 32768, 4, 1, false), (8192, 5120, 4, 1, false),
    (5120, 2304, 4, 1, false), (2304, 5120, 4, 1, false), (15360, 5120, 3, 1, false), (5120, 1280, 3, 1, false),
    (5120, 512, 3, 1, false), (1280, 32768, 3, 1, false), (8192, 5120, 3, 1, false), (5120, 2304, 3, 1, false),
    (2304, 5120, 3, 1, false),
];
/// The widest step: what the drafter of 32 requests proposes.
const DECODE: usize = 224;
const PREFILL: usize = 2048;

/// Repeatable pseudo-random words, a block of them repeated to `bytes`.
fn noise(seed: u64, bytes: usize, word: impl Fn(u16) -> u16) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let block = (0..bytes.min(2 * 524_287) / 2).flat_map(|_| {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        word((state >> 24) as u16).to_le_bytes()
    }).collect::<Vec<_>>();
    block.iter().copied().cycle().take(bytes).collect()
}

struct Card<'a> { library: &'a NativeLibrary, device: Device<'a> }
impl<'a> Card<'a> {
    fn plane(&self, contents: &[u8]) -> Result<Allocation<'a>> {
        let plane = Allocation::new(self.device, contents.len(), TEST)?;
        self.library.copy_h2d(plane.buffer, contents)?;
        Ok(plane)
    }
    fn read(&self, buffer: CuteafdDeviceBuffer, at: usize, bytes: usize) -> Result<Vec<u8>> {
        let mut host = vec![0u8; bytes];
        self.library.copy_d2h_quiescent(&mut host, crate::shared::prefix::view(buffer, at, bytes)?)?;
        Ok(host)
    }
    /// Any payload decodes to codebook values; `suh` and `svh` are signs of one and of a sixteenth.
    fn weights(&self, (k, n, bits, side, _): (usize, usize, usize, usize, bool)) -> Result<CoreWeights<'a>> {
        let seed = (k * 31 + n * 7 + bits) as u64;
        Ok(CoreWeights { payload: self.plane(&noise(seed, k * n * bits / 8, |word| word))?,
            suh: self.plane(&noise(seed + 1, k * 2, |word| 0x3c00 | word & 0x8000))?,
            svh: self.plane(&noise(seed + 2, n * 2, |word| 0x2c00 | word & 0x8000))?, shape: [n, k],
            side: if side == 2 { TrellisSide::Input } else { TrellisSide::Output }, bits, codebook: Exl3Codebook::Mul1, rotation: 128 })
    }
    /// BF16 rows of values between a half and two.
    fn rows(&self, seed: u64, rows: usize, k: usize) -> Result<Allocation<'a>> {
        self.plane(&noise(seed, rows * k * 2, |word| 0x3f00 | word & 0x80ff))
    }
    /// The counters of an owner between two launches.
    fn counters_are_zero(&self, shared: &CoreScratch<'_>) -> Result<()> {
        let mut regions = vec![shared.counters()?];
        if shared.fused_decode_counters_bytes > 0 { regions.push(shared.fused_decode_counters()?); }
        for region in regions {
            ensure!(self.read(region, 0, region.bytes)?.iter().all(|&byte| byte == 0), "a launch left counters behind");
        }
        Ok(())
    }
}

fn values(bytes: &[u8], f32: bool) -> Vec<f32> {
    if f32 { bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() }
    else { bytes.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect() }
}
fn distance(a: &[f32], b: &[f32]) -> f64 {
    let (mut off, mut all) = (0.0, 0.0);
    for (&a, &b) in a.iter().zip(b) { off += (f64::from(a) - f64::from(b)).powi(2); all += f64::from(b).powi(2); }
    (off / all).sqrt()
}

/// One matrix with its planes, on one stream.
struct Bench<'a> { card: &'a Card<'a>, weights: CoreWeights<'a>, input: Allocation<'a>, output: Allocation<'a>, matrix: CoreMatrix<'a>,
    shared: Rc<CoreScratch<'a>>, stream: *mut c_void, input_row: usize, output_row: usize }
impl Bench<'_> {
    fn views(&self, first: usize, rows: usize) -> Result<[CuteafdDeviceBuffer; 2]> {
        Ok([crate::shared::prefix::view(self.input.buffer, first * self.input_row, rows * self.input_row)?,
            crate::shared::prefix::view(self.output.buffer, first * self.output_row, rows * self.output_row)?])
    }
    fn launch(&self, first: usize, rows: usize, step: Step) -> Result<()> {
        self.matrix.begin_step(self.stream, step);
        let [input, output] = self.views(first, rows)?;
        // SAFETY: every plane outlives the stream, which `drain` empties before they are read.
        unsafe { self.matrix.launch(rows, input, &self.weights, output, self.stream) }
    }
    fn drain(&self) -> Result<()> { unsafe { self.card.library.cuda_stream_synchronize(self.stream) } }
    /// `rows` rows as one step, which must not write beyond them.
    fn step(&self, rows: usize, step: Step) -> Result<Vec<u8>> {
        let spare = (self.output.buffer.bytes - rows * self.output_row).min(self.output_row);
        let at = rows * self.output_row;
        self.card.library.copy_h2d(crate::shared::prefix::view(self.output.buffer, 0, at + spare)?, &vec![0xa5; at + spare])?;
        self.launch(0, rows, step)?;
        self.drain()?;
        let out = self.card.read(self.output.buffer, 0, at + spare)?;
        ensure!(out[at..].iter().all(|&byte| byte == 0xa5), "{rows} rows wrote beyond their output");
        self.card.counters_are_zero(&self.shared)?;
        Ok(out[..at].to_vec())
    }
}

/// Every row alone, then every step from 1 to 64 rows and wider ones in pieces: the same bits. So a verified row equals the
/// decoded one whatever runs beside it, also in a captured graph of a bucket's width whose other rows are stale. The exact
/// programs of wider servers hold the same among themselves. Prefill units of any width agree with both within rounding, over
/// the same scratch.
#[test]
#[ignore = "requires an SM120 GPU with V4.1's own dense-trellis programs"]
fn a_decoded_row_depends_on_no_other() -> Result<()> {
    let path = std::env::var("CUTEAFD_NATIVE_LIBRARY").unwrap_or_else(|_| "/opt/cuteafd/lib/libcuteafd_native.so".to_owned());
    // SAFETY: the operator's or the image's native library.
    let library = unsafe { NativeLibrary::load(std::path::Path::new(&path))? };
    let programs = open_programs(&library)?;
    library.cuda_set_device(0)?;
    let card = Card { library: &library, device: Device { library: &library, id: 0 } };
    for shape in SHAPES {
        // The launches of an RTX PRO 6000 and, run on it, those of an RTX 5090.
        for sms in [188, 170] {
            check_shape(&card, &programs, shape, sms).with_context(|| format!("{shape:?} with the launches of {sms} SMs"))?;
        }
    }
    Ok(())
}

fn check_shape<'a>(card: &'a Card<'a>, programs: &'a Programs<'a>, shape: (usize, usize, usize, usize, bool), sms: usize) -> Result<()> {
    let ((k, n, _, _, f32), started) = (shape, std::time::Instant::now());
    let (input_row, output_row) = (k * 2, n * if f32 { 4 } else { 2 });
    let prefill = if f32 { 0 } else { PREFILL };
    let bench = |kind| -> Result<Bench<'a>> {
        let weights = card.weights(shape)?;
        let rows = Rows { decode: DECODE, prefill, programs: kind };
        let stem = if f32 { "head" } else { "" };
        let shared = CoreScratch::with_sms(card.library, &[matrix(stem, &weights)?], rows, sms, TEST)?;
        card.library.copy_h2d(shared.scratch(), &vec![0xa5; shared.scratch().bytes])?;
        Ok(Bench { card, input: card.rows(3, DECODE.max(prefill), k)?, output: Allocation::new(card.device, DECODE.max(prefill) * output_row, TEST)?,
            matrix: CoreMatrix::new(programs, stem, &weights, &shared)?, weights, shared, stream: card.library.cuda_stream_create()?, input_row, output_row })
    };
    let mut kinds = Vec::new();
    for kind in [DecodePrograms::Fused, DecodePrograms::Exact] {
        let bench = bench(kind)?;
        for row in 0..DECODE { bench.launch(row, 1, Step::Decode)?; }
        bench.drain()?;
        let alone = card.read(bench.output.buffer, 0, DECODE * output_row)?;
        ensure!(values(&alone[..output_row], f32).iter().all(|value| value.is_finite()), "a row is not finite");
        let widest = kind.widest();
        for rows in (1..=64).chain([65, 127, 128, 129, DECODE]) {
            ensure!(bench.step(rows, Step::Decode)? == alone[..rows * output_row], "{kind:?}: a decoded row depends on the {rows} rows of its step");
        }
        for rows in if prefill == 0 { vec![] } else { vec![1, 2, 17, 64, 128, 129, 767, 1023, 1024, PREFILL] } {
            let unit = bench.step(rows, Step::Prefill)?;
            let same = rows.min(16) * output_row;
            let off = distance(&values(&unit[..same], f32), &values(&alone[..same], f32));
            ensure!(off < 0.02, "{kind:?}: a unit of {rows} rows is {off:.5} off the decoded rows");
            ensure!(bench.step(17, Step::Decode)? == alone[..17 * output_row], "{kind:?}: a decoded row depends on the unit before it");
        }
        for width in [1, 4, 8, 16, 32, 48, 64, 128].into_iter().filter(|&width| width <= widest) {
            unsafe { card.library.cuda_graph_begin_capture(bench.stream)?; }
            bench.launch(0, width, Step::Decode)?;
            // One launch; the engine's own captures refuse so small a graph.
            let graph = unsafe { card.library.cuda_graph_end_capture_for_test(bench.stream)? };
            let replays = (|| -> Result<()> {
                for live in [1, width.div_ceil(2), width] {
                    // Rows of an earlier step, here the worst there are: NaN.
                    let fresh = card.read(bench.input.buffer, 0, width * input_row)?;
                    let stale = [&fresh[..live * input_row], &[0xc0, 0x7f].repeat((width - live) * k)].concat();
                    card.library.copy_h2d(bench.views(0, width)?[0], &stale)?;
                    card.library.copy_h2d(bench.views(0, width)?[1], &vec![0; width * output_row])?;
                    unsafe { card.library.cuda_graph_launch(graph, bench.stream)?; }
                    bench.drain()?;
                    let out = card.read(bench.output.buffer, 0, live * output_row)?;
                    card.library.copy_h2d(bench.views(0, width)?[0], &fresh)?;
                    ensure!(out == alone[..live * output_row], "{kind:?}: {live} live rows in a graph of {width} depend on the stale ones");
                    card.counters_are_zero(&bench.shared)?;
                }
                Ok(())
            })();
            unsafe { card.library.cuda_graph_exec_destroy(graph)? };
            replays?;
        }
        kinds.push(values(&alone[..16 * output_row], f32));
        unsafe { card.library.cuda_stream_destroy(bench.stream)?; }
    }
    let off = distance(&kinds[0], &kinds[1]);
    println!("{shape:?} {sms} SMs: fused and exact {off:.6} apart, {:.1} s", started.elapsed().as_secs_f32());
    ensure!(off < 0.02, "fused and exact decode are {off:.5} apart");
    Ok(())
}

/// Two decode lanes replay their graphs side by side while prefill units run on a third stream, for `ROUNDS` rounds. Each owner
/// has its matrices on one scratch. Nothing is drained in between; at the end every output is what it was alone and no counter
/// is left.
#[test]
#[ignore = "requires an SM120 GPU with V4.1's own dense-trellis programs"]
fn two_lanes_and_prefill_leave_no_counters_behind() -> Result<()> {
    const ROUNDS: usize = 2000;
    let path = std::env::var("CUTEAFD_NATIVE_LIBRARY").unwrap_or_else(|_| "/opt/cuteafd/lib/libcuteafd_native.so".to_owned());
    // SAFETY: as above.
    let library = unsafe { NativeLibrary::load(std::path::Path::new(&path))? };
    let (programs, sms) = (open_programs(&library)?, library.sm_count()?);
    library.cuda_set_device(0)?;
    let card = &Card { library: &library, device: Device { library: &library, id: 0 } };
    // What a backbone layer runs on one RTX.
    let shapes = SHAPES.into_iter().filter(|shape| shape.2 == 5 && shape.3 == 1 && shape.1 != 1152).collect::<Vec<_>>();
    let weights = shapes.iter().map(|&shape| card.weights(shape)).collect::<Result<Vec<_>>>()?;
    let matrices = weights.iter().map(|weights| matrix("", weights)).collect::<Result<Vec<_>>>()?;
    for kind in [DecodePrograms::Fused, DecodePrograms::Exact] {
        struct Owner<'a> { shared: Rc<CoreScratch<'a>>, matrices: Vec<CoreMatrix<'a>>, planes: Vec<[Allocation<'a>; 2]>, stream: *mut c_void, rows: usize }
        let owner = |step: Step, rows: usize| -> Result<Owner<'_>> {
            let shared = CoreScratch::with_sms(&library, &matrices, Rows::of(rows, step, kind), sms, TEST)?;
            Ok(Owner { matrices: weights.iter().map(|weights| CoreMatrix::new(&programs, "", weights, &shared)).collect::<Result<_>>()?, shared,
                planes: shapes.iter().map(|shape| Ok([card.rows(rows as u64, rows, shape.0)?, Allocation::new(card.device, rows * shape.1 * 2, TEST)?]))
                    .collect::<Result<_>>()?, stream: library.cuda_stream_create()?, rows })
        };
        let run = |owner: &Owner<'_>| -> Result<()> {
            owner.shared.begin(owner.stream);
            for ((matrix, weights), [input, output]) in owner.matrices.iter().zip(&weights).zip(&owner.planes) {
                // SAFETY: all planes outlive the streams, which are drained below.
                unsafe { matrix.launch(owner.rows, input.buffer, weights, output.buffer, owner.stream)?; }
            }
            Ok(())
        };
        let drain = |owner: &Owner<'_>| unsafe { library.cuda_stream_synchronize(owner.stream) };
        let outputs = |owner: &Owner<'_>| owner.planes.iter().map(|[_, output]| card.read(output.buffer, 0, output.buffer.bytes)).collect::<Result<Vec<_>>>();
        let owners = [owner(Step::Decode, kind.widest())?, owner(Step::Decode, 7)?, owner(Step::Prefill, PREFILL)?];
        let mut alone = Vec::new();
        for owner in &owners { run(owner)?; drain(owner)?; alone.push(outputs(owner)?); card.counters_are_zero(&owner.shared)?; }
        let mut graphs = Vec::new();
        for lane in &owners[..2] {
            unsafe { library.cuda_graph_begin_capture(lane.stream)?; }
            run(lane)?;
            graphs.push(unsafe { library.cuda_graph_end_capture_topology(lane.stream)? }.0);
        }
        let started = std::time::Instant::now();
        for round in 0..ROUNDS {
            for (lane, &graph) in owners[..2].iter().zip(&graphs) {
                // Now and then an eager step between the replays.
                if round % 10 == 9 { run(lane)? } else { unsafe { library.cuda_graph_launch(graph, lane.stream)? } }
            }
            if round % 4 == 0 { run(&owners[2])?; }
            if round % 200 == 199 { for owner in &owners { drain(owner)?; card.counters_are_zero(&owner.shared)?; } }
        }
        for (owner, alone) in owners.iter().zip(&alone) {
            drain(owner)?;
            card.counters_are_zero(&owner.shared)?;
            ensure!(outputs(owner)? == *alone, "{kind:?}: {} rows differ after {ROUNDS} rounds beside the other owners", owner.rows);
        }
        println!("{kind:?}: {ROUNDS} rounds of two lanes and prefill, {:.1} s", started.elapsed().as_secs_f32());
        for graph in graphs { unsafe { library.cuda_graph_exec_destroy(graph)?; } }
        for owner in &owners { unsafe { library.cuda_stream_destroy(owner.stream)?; } }
    }
    Ok(())
}
