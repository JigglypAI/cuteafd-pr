//! Position-by-position ERNIE proposal selection over one fixed eight-member wave.
use super::{check, dspark::{MEMBERS, WIDTH}};
use crate::{CuteafdDeviceBuffer as Buffer, NativeLibrary};
use anyhow::{Result, ensure};
use std::ffi::c_void;

const VOCAB: usize = 201216;
const HIDDEN: usize = 4096;
const MARKOV: usize = 256;
const CHOICE: usize = 8;
const TILE: usize = 128;
type Select = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32;
type Seed = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> i32;
type Advance = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, i32, *mut c_void) -> i32;
type Confidence = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, i32, *mut c_void) -> i32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadShard {
    rank: usize,
    ranks: usize,
}
impl HeadShard {
    pub fn new(rank: usize, ranks: usize) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && rank < ranks, "ERNIE proposal vocabulary shard");
        Ok(Self { rank, ranks })
    }
    pub fn logits(self) -> usize { MEMBERS * WIDTH * self.width() * 4 }
    pub fn tiles(self) -> usize { MEMBERS * self.width().div_ceil(TILE) * CHOICE }
    pub fn choices(self) -> usize { MEMBERS * CHOICE }
    pub fn ids(self) -> usize { MEMBERS * (WIDTH + 1) * 4 }
    pub fn probabilities(self) -> usize { MEMBERS * WIDTH * 4 }
    pub fn peer_choices(self) -> usize { if self.ranks == 2 && self.rank == 0 { self.choices() } else { 0 } }
    pub fn width(self) -> usize { VOCAB / self.ranks }
    fn position(self, position: usize) -> Result<i32> {
        ensure!(position < WIDTH, "ERNIE proposal position");
        Ok(position as i32)
    }
}

pub struct DraftHead<'a> {
    lib: &'a NativeLibrary,
    shard: HeadShard,
    select: Select,
    seed: Seed,
    advance: Advance,
    confidence: Confidence,
}

impl NativeLibrary {
    pub fn ernie_draft_head(&self, shard: HeadShard) -> Result<DraftHead<'_>> {
        // SAFETY: all three C ABIs are defined in native/families/ernie55_flash/cuda/draft_head.cu.
        unsafe {
            Ok(DraftHead { lib: self, shard,
                select: *self.lib.get(b"cuteafd_ernie55_draft_select")?,
                seed: *self.lib.get(b"cuteafd_ernie55_draft_seed")?,
                advance: *self.lib.get(b"cuteafd_ernie55_draft_advance")?,
                confidence: *self.lib.get(b"cuteafd_ernie55_draft_confidence")? })
        }
    }
}
impl DraftHead<'_> {
    /// # Safety
    /// The anchor IDs (or -1 for masked members) and ID matrix are live on the lead stream.
    pub unsafe fn seed(&self, anchors: Buffer, ids: Buffer, stream: *mut c_void) -> Result<()> {
        ensure!(self.shard.rank == 0, "ERNIE proposals seed on the lead");
        check(MEMBERS, ids, self.shard.ids(), &[(anchors, MEMBERS * 4)])?;
        // SAFETY: all lanes of the disjoint ID matrix are initialized before subsequent peer reads.
        let status = unsafe { (self.seed)(anchors.ptr, ids.ptr, stream) };
        self.lib.status_to_result("ERNIE proposal seed", status)
    }

    /// # Safety
    /// Inputs and scratch stay live on this device and stream. The previous token is
    /// initialized per member, with -1 encoding masked members. Base logits are pre-multimax.
    pub unsafe fn select(&self, pos: usize, logits: Buffer, lookup: Buffer, w2: Buffer,
        ranges: Buffer, ts: Buffer, ids: Buffer, tiles: Buffer, choices: Buffer, stream: *mut c_void) -> Result<()> {
        let s = self.shard;
        let pos = s.position(pos)?;
        let inputs = [(logits, s.logits()), (lookup, VOCAB * MARKOV * 2), (w2, s.width() * MARKOV * 2),
            (ranges, 8), (ts, 8), (ids, s.ids())];
        check(MEMBERS, tiles, s.tiles(), &inputs)?;
        check(MEMBERS, choices, s.choices(), &inputs)?;
        check(MEMBERS, choices, s.choices(), &[(tiles, s.tiles())])?;
        // SAFETY: both writable owners are disjoint from all inputs and one another.
        let status = unsafe { (self.select)(logits.ptr, lookup.ptr, w2.ptr, ranges.ptr, ts.ptr, ids.ptr,
            tiles.ptr, choices.ptr, pos, s.width() as i32, (s.rank * s.width()) as i32, stream) };
        self.lib.status_to_result("ERNIE proposal select", status)
    }
    /// # Safety
    /// On TP2, the peer choices have completed their copy onto the lead device before launch.
    /// The ID matrix is initialized through column pos and survives this stream's writes.
    pub unsafe fn advance(&self, pos: usize, choices: Buffer, peer: Option<Buffer>, ids: Buffer,
        stream: *mut c_void) -> Result<()> {
        let s = self.shard;
        let pos = s.position(pos)?;
        ensure!(s.rank == 0 && peer.is_some() == (s.ranks == 2), "ERNIE proposal merge shard ownership");
        check(MEMBERS, ids, s.ids(), &[(choices, s.choices())])?;
        if let Some(peer) = peer { check(MEMBERS, ids, s.ids(), &[(peer, s.choices())])?; }
        // SAFETY: this fixed-width kernel writes only the next column, after reading the preceding one.
        let status = unsafe { (self.advance)(choices.ptr, peer.map_or(std::ptr::null_mut(), |p| p.ptr),
            ids.ptr, pos, stream) };
        self.lib.status_to_result("ERNIE proposal advance", status)
    }
    /// # Safety
    /// The lead's pre-normalization head features, lookup, confidence weight, IDs and
    /// output matrix are live and ordered on its stream. Scores are sigmoid probabilities.
    pub unsafe fn confidence(&self, pos: usize, hidden: Buffer, lookup: Buffer, weight: Buffer,
        ids: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        let s = self.shard;
        let pos = s.position(pos)?;
        ensure!(s.rank == 0, "ERNIE confidence belongs to lead");
        check(MEMBERS, output, s.probabilities(), &[(hidden, MEMBERS * WIDTH * HIDDEN * 2),
            (lookup, VOCAB * MARKOV * 2), (weight, (HIDDEN + MARKOV) * 2), (ids, s.ids())])?;
        // SAFETY: all disjointness and size checks precede this stream-ordered launch.
        let status = unsafe { (self.confidence)(hidden.ptr, lookup.ptr, weight.ptr, ids.ptr, output.ptr, pos, stream) };
        self.lib.status_to_result("ERNIE proposal confidence", status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proposal_owners_match_the_fixed_wave_and_true_vocab_tail() -> Result<()> {
        for (rank, ranks) in [(0,1), (0,2), (1,2)] {
            let s = HeadShard::new(rank, ranks)?;
            assert_eq!(s.logits(), 56 * 201216 * 4 / ranks);
            assert_eq!(s.tiles(), 8 * if ranks == 1 { 1572 } else { 786 } * 8);
            assert_eq!((s.choices(), s.ids(), s.probabilities()), (64, 256, 224));
            assert_eq!(s.peer_choices(), if (rank, ranks) == (0, 2) {64} else {0});
            assert!(s.position(7).is_err());
        }
        assert!(HeadShard::new(2,2).is_err());
        Ok(())
    }
}
