//! Private end-to-end proposal waves. The shared scheduler owns how many of
//! the seven returned positions to admit for each request.
use super::{draft::DraftWeights, draft_context::DraftContext, forward::{F32Meet, Forward},
    proposal, stage::{self, WaveOperands}};
use crate::shared::{distributed_head::Handoff, memory::{HostAllocation, Tag, device::{Device, Stream}},
    peer_split::PeerExchange};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, ernie55_flash::dspark::{DraftWindow, MEMBERS, WIDTH}};
use cuteafd_loader::families::ernie55_flash::{fit::{DraftRank, DRAFT_EXPERT_ROWS as ROWS, WAVE_INPUT_BYTES}, execution::PairTransportAdmission};

#[derive(Clone, Copy)]
pub(super) struct Member { pub slot: usize, pub end: u64, pub anchor: u32 }
pub(super) struct Prediction { pub ids: [u32; WIDTH], pub probabilities: [f32; WIDTH] }

struct PackedWave {
    tokens: [u32; ROWS],
    positions: [i32; ROWS],
    windows: [DraftWindow; MEMBERS],
    anchors: [i32; MEMBERS],
}
impl PackedWave {
    fn new(members: &[Member], noise: u32, phase_rows: usize) -> Result<Self> {
        ensure!(noise < 201216 && (1..=1048576).contains(&phase_rows), "ERNIE wave model geometry");
        let slots = members.iter().map(|m| (m.slot, m.end)).collect::<Vec<_>>();
        let mut out = Self { tokens: [noise; ROWS], positions: [0; ROWS], windows: DraftWindow::wave(&slots)?, anchors: [-1; MEMBERS] };
        for (i, m) in members.iter().enumerate() {
            ensure!(m.anchor < 201216 && m.end.checked_add(WIDTH as u64).is_some_and(|end| end <= phase_rows as u64),
                "ERNIE proposal anchor or absolute position exceeds admission");
            out.tokens[i * WIDTH] = m.anchor;
            out.anchors[i] = m.anchor as i32;
            for pos in 0..WIDTH { out.positions[i * WIDTH + pos] = (m.end + pos as u64) as i32; }
        }
        Ok(out)
    }
    fn encode(&self, dst: &mut [u8]) -> Result<()> {
        ensure!(dst.len() == WAVE_INPUT_BYTES, "ERNIE wave input staging");
        let mut words = dst.chunks_exact_mut(4);
        for word in self.tokens.map(u32::to_ne_bytes).into_iter()
            .chain(self.positions.map(i32::to_ne_bytes))
            .chain(self.windows.iter().flat_map(|w| w.words().map(i32::to_ne_bytes)))
            .chain(self.anchors.map(i32::to_ne_bytes)) {
            words.next().context("ERNIE wave metadata extent")?.copy_from_slice(&word);
        }
        ensure!(words.next().is_none(), "ERNIE wave metadata footprint");
        Ok(())
    }
}

pub(super) struct WaveIo<'a> { device: Device<'a>, host: HostAllocation<'a> }
impl<'a> WaveIo<'a> {
    pub fn new(device: Device<'a>, rank: usize, admitted: &DraftRank) -> Result<Self> {
        ensure!(admitted.wave_pinned == cuteafd_loader::families::ernie55_flash::fit::wave_pinned(rank),
            "ERNIE wave pinned admission differs");
        let host = device.run(|| HostAllocation::new(device.library, admitted.wave_pinned, Tag::staging("ernie55_flash/dspark-wave")))?;
        Ok(Self { device, host })
    }

    unsafe fn upload(&mut self, packed: &PackedWave, destination: Buffer, phase: Buffer, stream: &Stream<'_>) -> Result<(Buffer, Buffer, WaveOperands)> {
        ensure!(stream.device.id == self.device.id && phase.device_id == self.device.id && phase.bytes % 256 == 0
            && destination.device_id == self.device.id && destination.bytes == WAVE_INPUT_BYTES, "ERNIE wave metadata device");
        let bytes = &mut self.host.bytes_mut()[..WAVE_INPUT_BYTES];
        packed.encode(bytes)?;
        // SAFETY: the full wave drains before this instance reuses its pinned input bytes.
        self.device.run(|| unsafe { self.device.library.copy_h2d_async(destination, bytes, stream.raw) })?;
        let b = |off, bytes| Buffer {ptr: destination.ptr.wrapping_byte_add(off), bytes, ..destination};
        let positions = b(ROWS * 4, ROWS * 4);
        let windows = b(ROWS * 8, MEMBERS * 12);
        let anchors = b(ROWS * 8 + MEMBERS * 12, MEMBERS * 4);
        Ok((b(0, ROWS * 4), anchors, WaveOperands { positions, windows, plain_phase: phase, phase_rows: phase.bytes / 256 }))
    }

    unsafe fn collect(&mut self, members: &[Member], ids: Buffer, confidence: Buffer, stream: &Stream<'_>) -> Result<Vec<Prediction>> {
        let bytes = &mut self.host.bytes_mut()[WAVE_INPUT_BYTES..];
        let (tokens, scores) = bytes.split_at_mut(MEMBERS * (WIDTH + 1) * 4);
        ensure!(stream.device.id == self.device.id && tokens.len() == ids.bytes && scores.len() == confidence.bytes
            && ids.device_id == self.device.id && confidence.device_id == self.device.id, "ERNIE result receipt");
        self.device.run(|| unsafe {
            self.device.library.copy_d2h_async(tokens, ids, stream.raw)?;
            self.device.library.copy_d2h_async(scores, confidence, stream.raw)?;
            stream.drain()
        })?;
        let mut out = Vec::with_capacity(members.len());
        for (m, member) in members.iter().enumerate() {
            let first = m * (WIDTH + 1) * 4;
            let anchor = u32::from_ne_bytes(tokens[first..first + 4].try_into()?);
            ensure!(anchor == member.anchor, "ERNIE proposal anchor changed");
            let mut row = Prediction { ids: [0; WIDTH], probabilities: [0.; WIDTH] };
            for i in 0..WIDTH {
                let at = first + (i + 1) * 4;
                row.ids[i] = u32::from_ne_bytes(tokens[at..at + 4].try_into()?);
                let at = (m * WIDTH + i) * 4;
                row.probabilities[i] = f32::from_ne_bytes(scores[at..at + 4].try_into()?);
                ensure!(row.ids[i] < 201216 && (0.0..=1.0).contains(&row.probabilities[i]), "invalid ERNIE proposal output");
            }
            out.push(row);
        }
        Ok(out)
    }
}
fn check_frontiers(ctx: &DraftContext<'_>, members: &[Member]) -> Result<()> {
    for member in members { ensure!(ctx.frontier(member.slot)?.unwrap_or(0) == member.end, "ERNIE stale proposal frontier"); }
    Ok(())
}

/// # Safety
/// The target and draft use the same serialized stream. The caller holds all
/// context slots, phase tables and weight sets until this wave returns.
pub(super) unsafe fn one<'a>(weights: &mut DraftWeights<'a>, target: &Forward<'_, 'a>,
    ctx: &DraftContext<'a>, phase: Buffer, stream: &Stream<'_>, members: &[Member], abort: &mut dyn FnMut()) -> Result<Vec<Prediction>> {
    check_frontiers(ctx, members)?;
    let packed = PackedWave::new(members, weights.noise, phase.bytes / 256)?;
    let result = (|| unsafe {
        let (tokens, anchors, wave) = weights.io.upload(&packed, weights.stages.b("wave")?, phase, stream)?;
        let input = weights.stages.b("output_residual")?;
        target.embed(tokens, input, ROWS, stream)?;
        let residual = stage::run_one(weights, ctx, wave, input, stream, abort)?;
        proposal::propose_one(weights, target.weights, residual, anchors, stream)?;
        weights.io.collect(members, weights.proposal.ids, weights.proposal.confidence.context("ERNIE lead confidence")?, stream)
    })();
    if result.is_err() { abort(); stream.drain_or_abort("ERNIE draft failed wave"); }
    result
}

/// # Safety
/// Both target/draft shard pairs, physical ring slots, exchange and handoff are
/// exclusively owned until all queued reads and writes from this wave have drained.
pub(super) unsafe fn pair<'a>(mut weights: [&mut DraftWeights<'a>; 2], targets: [&Forward<'_, 'a>; 2],
    contexts: [&DraftContext<'a>; 2], phases: [Buffer; 2], members: &[Member], exchange: &PeerExchange<'_>,
    meet: &F32Meet<'_>, handoff: &Handoff<'_>, abort: &mut dyn FnMut()) -> Result<Vec<Prediction>> {
    ensure!(weights[0].noise == weights[1].noise && phases[0].bytes == phases[1].bytes, "ERNIE pair proposal geometry");
    let packed = PackedWave::new(members, weights[0].noise, phases[0].bytes / 256)?;
    let streams = handoff.streams();
    for i in 0..2 {
        check_frontiers(contexts[i], members)?;
        ensure!(exchange.device(i) == streams[i].device.id && exchange.stream(i) == streams[i].raw
            && exchange.abort_word(i)?.is_some(), "ERNIE paired wave transport");
    }
    exchange.require_live()?;
    let result = (|| unsafe {
        let mut waves = Vec::with_capacity(2);
        let mut input = [Buffer::default(); 2];
        let mut anchors = Buffer::default();
        let slot = PairTransportAdmission::VHA;
        for i in 0..2 {
            let w = &mut weights[i];
            let (tokens, a, wave) = w.io.upload(&packed, w.stages.b("wave")?, phases[i], streams[i])?;
            if i == 0 { anchors = a; }
            waves.push(wave);
            // The attention residual is overwritten after local embedding columns have been joined.
            let local = w.stages.b("attention_residual")?;
            targets[i].embed(tokens, local, ROWS, streams[i])?;
            exchange.push(i, slot, local.ptr, ROWS * 4 * 2048 * 2)?;
        }
        for i in 0..2 {
            exchange.wait(i, slot)?;
            let peer = exchange.recv_buffer(i, slot)?;
            let local = weights[i].stages.b("attention_residual")?;
            let halves = if i == 0 { [local, peer] } else { [peer, local] };
            input[i] = weights[i].stages.b("output_residual")?;
            super::executor::join_embedding_halves(halves, input[i], ROWS, streams[i])?;
        }
        handoff.barrier()?;
        let [w0, w1] = &mut weights;
        let residual = stage::run_pair([w0, w1], contexts, [waves[0], waves[1]], input, streams, exchange, meet, abort)?;
        proposal::propose_pair([w0, w1], targets.map(|t| t.weights), residual, anchors, handoff)?;
        let ids = w0.proposal.ids;
        let confidence = w0.proposal.confidence.context("ERNIE lead confidence")?;
        let result = w0.io.collect(members, ids, confidence, streams[0])?;
        streams[1].drain()?;
        Ok(result)
    })();
    if result.is_err() {
        abort();
        for stream in streams { stream.drain_or_abort("ERNIE paired draft failed wave"); }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ernie_fixed_proposal_wave_packs_noise_and_absolute_positions() -> Result<()> {
        let cfg = ErnieConfig::from_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))?)?;
        assert_eq!(cfg.dspark_block, WIDTH);
        for count in [1, 8, 32, 33, 64] {
            let members = (0..count).map(|slot| Member { slot, anchor: 201215 - slot as u32, end: 126 + slot as u64 }).collect::<Vec<_>>();
            for slice in members.chunks(MEMBERS) {
                let wave = PackedWave::new(slice, 1024, 4096)?;
                for (i, m) in slice.iter().enumerate() {
                    assert_eq!(wave.tokens[i * WIDTH], m.anchor);
                    assert!(wave.tokens[i * WIDTH + 1..(i+1)*WIDTH].iter().all(|&t| t == 1024));
                    assert_eq!(wave.positions[i*WIDTH..(i+1)*WIDTH], (m.end as i32..m.end as i32+7).collect::<Vec<_>>());
                }
                assert!(wave.windows[slice.len()..].iter().all(|d| *d == DraftWindow::MASKED));
                assert!(wave.anchors[slice.len()..].iter().all(|&id| id == -1));
                assert!(wave.positions[slice.len()*WIDTH..].iter().all(|&pos| pos == 0));
                let mut bytes = [0u8; WAVE_INPUT_BYTES];
                wave.encode(&mut bytes)?;
            }
        }
        assert!(PackedWave::new(&[Member { slot: 0, end: u64::MAX, anchor: 5 }], 1024, 4096).is_err());
        Ok(())
    }
    use cuteafd_loader::families::ernie55_flash::Ernie55FlashConfig as ErnieConfig;
}
