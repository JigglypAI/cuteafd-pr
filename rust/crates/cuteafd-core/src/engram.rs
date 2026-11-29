//! Official V4.1 engram addressing with transactional, request-owned history.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct EngramError(&'static str);
type Result<T> = std::result::Result<T, EngramError>;
macro_rules! ensure {
    ($condition:expr, $message:expr $(,)?) => {
        if !$condition {
            return Err(EngramError($message));
        }
    };
}
use std::sync::{
    atomic::{AtomicU64, Ordering},
    OnceLock,
};

pub const ENGRAM_LAYERS: [u32; 2] = [1, 14];
pub const ENGRAM_ROWS: [u64; 2] = [384_006_168, 384_016_682];
pub const ENGRAM_COMPRESSED_VOCAB: u32 = 99_092;
// NumPy default_rng(10007 * layer).integers(0, (INT64_MAX / 99092) / 2, 4) * 2 + 1.
const MULTIPLIERS: [[u64; 4]; 2] = [
    [
        76632096046245,
        4839876093313,
        35959672319349,
        73987337458391,
    ],
    [
        67716810739261,
        51510806800915,
        30921347202721,
        82619226485591,
    ],
];

fn primes() -> &'static [[u64; 24]; 2] {
    static PRIMES: OnceLock<[[u64; 24]; 2]> = OnceLock::new();
    PRIMES.get_or_init(|| {
        let mut result = [[0; 24]; 2];
        let mut candidate = 16_000_000_u64;
        for layer in &mut result {
            for prime in layer {
                loop {
                    candidate += 1;
                    if candidate % 2 != 0
                        && (3..)
                            .step_by(2)
                            .take_while(|d| d * d <= candidate)
                            .all(|d| candidate % d != 0)
                    {
                        *prime = candidate;
                        break;
                    }
                }
            }
        }
        result
    })
}

/// Head tables per engram layer.
pub const ENGRAM_HEADS: usize = 24;
/// Engram columns a host can own: 24 head tables x 2 engram layers. Column `c`
/// is head `c % 24` of engram layer index `c / 24` (0 = model layer 1,
/// 1 = model layer 14). A head table is a contiguous row range, so a column is
/// a contiguous byte range of the checkpoint (`row_id * 264`).
pub const ENGRAM_COLUMNS: usize = ENGRAM_HEADS * 2;

/// Row-id range `[start, end)` of head table `head` in engram layer index
/// `layer` (0/1, not the model layer id). Row ids are the concatenation of the
/// 24 head tables, so head `h` starts at `sum(primes[layer][..h])`.
pub fn engram_column_range(layer: usize, head: usize) -> Option<(u64, u64)> {
    let primes = primes().get(layer)?;
    let prime = *primes.get(head)?;
    let start: u64 = primes[..head].iter().sum();
    Some((start, start + prime))
}

/// The column (`0..ENGRAM_COLUMNS`) holding `row` of engram layer index `layer`.
pub fn engram_column_for_row(layer: usize, row: u64) -> Option<usize> {
    let primes = primes().get(layer)?;
    let mut start = 0u64;
    for (head, prime) in primes.iter().enumerate() {
        if row < start + prime {
            return Some(layer * ENGRAM_HEADS + head);
        }
        start += prime;
    }
    None
}

/// A malformed column-to-host map.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("engram column map: {0}")]
pub struct EngramColumnMapError(String);

/// Which host owns each of the [`ENGRAM_COLUMNS`] engram columns. This table
/// replaces the old compiled `ENGRAM_SHARDS = 6` / `engram_shard_for_row`
/// (one shard per Spark at TP6): the layout is config, not a constant.
///
/// Spelling (one config value): `even:<hosts>` splits the columns evenly, or a
/// comma list of exactly 48 host indices in column order (`c = layer * 24 +
/// head`). Hosts are `0..hosts`, and every host must own at least one column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramColumnMap {
    hosts: usize,
    owner: [u16; ENGRAM_COLUMNS],
}

impl EngramColumnMap {
    /// The even split. Basis: `48 / hosts` columns per host (the first
    /// `48 % hosts` hosts take one more). Columns are dealt in head-major order
    /// (head 0 of both layers, then head 1, ...), so every host holds the same
    /// heads of both layers and each token's two layer lookups load the same
    /// hosts equally; at 6 hosts this is exactly the old 6 x (4 heads x 2
    /// layers) shard layout.
    pub fn even(hosts: usize) -> std::result::Result<Self, EngramColumnMapError> {
        if hosts == 0 || hosts > ENGRAM_COLUMNS {
            return Err(EngramColumnMapError(format!(
                "even split needs 1..={ENGRAM_COLUMNS} hosts, got {hosts}")));
        }
        let mut owner = [0u16; ENGRAM_COLUMNS];
        for head in 0..ENGRAM_HEADS {
            for layer in 0..2 {
                let dealt = head * 2 + layer;
                owner[layer * ENGRAM_HEADS + head] = (dealt * hosts / ENGRAM_COLUMNS) as u16;
            }
        }
        Ok(Self { hosts, owner })
    }

    /// An explicit owner per column (`owner[c]` for column `c`).
    pub fn explicit(owner: &[usize]) -> std::result::Result<Self, EngramColumnMapError> {
        if owner.len() != ENGRAM_COLUMNS {
            return Err(EngramColumnMapError(format!(
                "explicit map needs {ENGRAM_COLUMNS} host indices, got {}", owner.len())));
        }
        let hosts = owner.iter().copied().max().unwrap_or(0) + 1;
        if hosts > ENGRAM_COLUMNS {
            return Err(EngramColumnMapError(format!("host index {} has no column to own", hosts - 1)));
        }
        let mut table = [0u16; ENGRAM_COLUMNS];
        for (column, &host) in owner.iter().enumerate() {
            table[column] = host as u16;
        }
        if let Some(idle) = (0..hosts).find(|host| !owner.contains(host)) {
            return Err(EngramColumnMapError(format!("host {idle} owns no column (hosts are 0..{hosts})")));
        }
        Ok(Self { hosts, owner: table })
    }

    /// Parse the config spelling (see the type docs).
    pub fn parse(value: &str) -> std::result::Result<Self, EngramColumnMapError> {
        let value = value.trim();
        if let Some(hosts) = value.strip_prefix("even:") {
            let hosts = hosts.trim().parse::<usize>().map_err(|_| EngramColumnMapError(format!(
                "`{value}`: the host count after `even:` is not an integer")))?;
            return Self::even(hosts);
        }
        let owner = value.split(',').map(|field| field.trim().parse::<usize>()).collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| EngramColumnMapError(format!(
                "`{value}` is neither `even:<hosts>` nor {ENGRAM_COLUMNS} comma-separated host indices")))?;
        Self::explicit(&owner)
    }

    pub fn hosts(&self) -> usize { self.hosts }
    /// The host owning column `column`.
    pub fn owner(&self, column: usize) -> Option<usize> { self.owner.get(column).map(|&host| host as usize) }
    /// The host owning `row` of engram layer index `layer` (0/1).
    pub fn owner_of_row(&self, layer: usize, row: u64) -> Option<usize> {
        self.owner(engram_column_for_row(layer, row)?)
    }
    /// The columns `host` owns, ascending.
    pub fn columns_of(&self, host: usize) -> Vec<usize> {
        (0..ENGRAM_COLUMNS).filter(|&column| self.owner[column] as usize == host).collect()
    }
}

pub type EngramHashes = [[u64; 24]; 2];

fn hash(tokens: [u32; 4]) -> EngramHashes {
    let mut result = [[0; 24]; 2];
    for layer in 0..2 {
        let mut rolling = tokens[0] as u64 * MULTIPLIERS[layer][0];
        let mut offset = 0;
        for order in 1..4 {
            rolling ^= tokens[order] as u64 * MULTIPLIERS[layer][order];
            for head in 0..8 {
                let column = (order - 1) * 8 + head;
                let prime = primes()[layer][column];
                result[layer][column] = rolling % prime + offset;
                offset += prime;
            }
        }
    }
    result
}

/// Only three preceding compressed IDs are needed, regardless of context length.
/// None is a sequence/image barrier, which pads this and every older lookback.
#[derive(Debug)]
pub struct EngramHistory {
    owner: u64,
    generation: u64,
    position: u64,
    recent: [Option<u32>; 3],
    pad: u32,
}

pub struct EngramBatch {
    owner: u64,
    generation: u64,
    position: u64,
    recent: [Option<u32>; 3],
    tokens: Vec<Option<u32>>,
    hashes: Vec<EngramHashes>,
}

/// A private preparation frontier for known prompt tokens. Advancing this cursor
/// never accepts tokens into the request history. Batches must still commit in
/// order against the original history after execution succeeds.
pub struct EngramPrefillCursor {
    history: EngramHistory,
}
impl EngramPrefillCursor {
    /// Use this history with the ordinary token-map/prefetch preparation path.
    pub fn history(&self) -> &EngramHistory { &self.history }
    /// Reserve a fully known prompt batch; partial speculative acceptance must
    /// use the original history and discard dependent prepared batches.
    pub fn advance_full(&mut self, batch: &EngramBatch) -> Result<()> {
        ensure!(!batch.tokens.is_empty(), "empty engram prefill reservation");
        self.history.commit(batch, batch.tokens.len())
    }
}

impl EngramBatch {
    pub fn hashes(&self) -> &[EngramHashes] {
        &self.hashes
    }
    pub fn is_image(&self, row: usize) -> Option<bool> {
        self.tokens.get(row).map(Option::is_none)
    }
    /// Excludes image rows because their engram residual contribution is zero.
    pub fn prefetch_rows(&self, layer: usize) -> Result<Vec<u64>> {
        ensure!(
            layer < ENGRAM_LAYERS.len(),
            "engram layer index out of range"
        );
        Ok(self
            .hashes
            .iter()
            .zip(&self.tokens)
            .filter(|(_, token)| token.is_some())
            .flat_map(|(hashes, _)| hashes[layer])
            .collect())
    }
}

impl EngramHistory {
    pub fn new(pad: u32) -> Result<Self> {
        ensure!(
            pad < ENGRAM_COMPRESSED_VOCAB,
            "engram padding ID out of range"
        );
        static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);
        let owner = NEXT_OWNER
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| EngramError("engram request identity exhausted"))?;
        Ok(Self {
            owner,
            generation: 0,
            position: 0,
            recent: [None; 3],
            pad,
        })
    }

    pub fn prefill_cursor(&self) -> EngramPrefillCursor {
        EngramPrefillCursor { history: Self {
            owner: self.owner, generation: self.generation, position: self.position,
            recent: self.recent, pad: self.pad,
        } }
    }

    /// Copy the committed token lookback under a fresh request identity. Batches
    /// prepared for the original request must never be accepted by its fork.
    pub fn fork(&self) -> Result<Self> {
        let mut fork = Self::new(self.pad)?;
        fork.position = self.position;
        fork.recent = self.recent;
        Ok(fork)
    }

    /// Restore the complete three-token lookback at an absolute frontier under
    /// a fresh identity. `recent` is chronological and uses None for image
    /// barriers. No hashes or table reads for the older prefix are necessary.
    pub fn from_recent(pad: u32, position: u64, recent: &[Option<u32>]) -> Result<Self> {
        ensure!(recent.len() == position.min(3) as usize,
            "engram resume requires the complete bounded lookback");
        ensure!(recent.iter().flatten().all(|&t| t < ENGRAM_COMPRESSED_VOCAB),
            "compressed engram resume ID out of range");
        let mut history = Self::new(pad)?;
        for &token in recent {
            history.recent = [token, history.recent[0], history.recent[1]];
        }
        history.position = position;
        Ok(history)
    }

    pub fn pad_id(&self) -> u32 {
        self.pad
    }

    /// The committed lookback in chronological order, `min(position, 3)` entries (None: an
    /// image barrier): with `pad_id` and `position`, what [`EngramHistory::from_recent`] needs to
    /// rebuild this history under a fresh identity.
    pub fn lookback(&self) -> Vec<Option<u32>> {
        let count = self.position.min(3) as usize;
        self.recent[..count].iter().rev().copied().collect()
    }

    pub fn position(&self) -> u64 {
        self.position
    }

    /// Prepare prefill, decode, or verification rows without changing committed history.
    pub fn prepare(
        &self,
        start: u64,
        tokens: &[Option<u32>],
        max_rows: usize,
    ) -> Result<EngramBatch> {
        ensure!(
            start == self.position,
            "engram batch position differs from committed history"
        );
        ensure!(
            tokens.len() <= max_rows,
            "engram batch exceeds row capacity"
        );
        ensure!(
            tokens
                .iter()
                .flatten()
                .all(|&token| token < ENGRAM_COMPRESSED_VOCAB),
            "compressed engram ID out of range"
        );
        ensure!(
            start.checked_add(tokens.len() as u64).is_some(),
            "engram position overflow"
        );
        let mut recent = self.recent;
        let mut hashes = Vec::with_capacity(tokens.len());
        for &token in tokens {
            let mut padded = [self.pad; 4];
            let mut blocked = false;
            for (i, value) in std::iter::once(token).chain(recent).enumerate() {
                blocked |= value.is_none();
                if !blocked {
                    padded[i] = value.unwrap();
                }
            }
            hashes.push(hash(padded));
            recent = [token, recent[0], recent[1]];
        }
        Ok(EngramBatch {
            owner: self.owner,
            generation: self.generation,
            position: self.position,
            recent: self.recent,
            tokens: tokens.to_vec(),
            hashes,
        })
    }

    /// Commit only the accepted prefix; rejected rows leave no history behind.
    pub fn commit(&mut self, batch: &EngramBatch, accepted: usize) -> Result<()> {
        self.validate_commit(batch, accepted)?;
        for &token in &batch.tokens[..accepted] {
            self.recent = [token, self.recent[0], self.recent[1]];
        }
        self.position += accepted as u64;
        self.generation += 1;
        Ok(())
    }

    /// Validate every request in a physical wave before mutating any history.
    pub fn validate_commit(&self, batch: &EngramBatch, accepted: usize) -> Result<()> {
        ensure!(
            batch.owner == self.owner && batch.generation == self.generation
                && batch.position == self.position && batch.recent == self.recent,
            "stale or foreign engram batch"
        );
        ensure!(
            accepted <= batch.tokens.len(),
            "engram acceptance exceeds batch length"
        );
        self.generation
            .checked_add(1)
            .ok_or_else(|| EngramError("engram generation overflow"))?;
        self.position
            .checked_add(accepted as u64)
            .ok_or_else(|| EngramError("engram position overflow"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn bounded_resume_matches_full_history_hashes_and_rejects_foreign_batches() -> super::Result<()> {
        let tokens: Vec<_> = (0..137).map(|i| if i % 17 == 0 { None }
            else { Some(i * 19) }).collect();
        let mut full = super::EngramHistory::new(2)?;
        for position in 0..=tokens.len() {
            let recent = &tokens[position.saturating_sub(3)..position];
            let mut resumed = super::EngramHistory::from_recent(2, position as u64, recent)?;
            let next = [Some(71), None, Some(83), Some(97)];
            let expected = full.prepare(position as u64, &next, next.len())?;
            let actual = resumed.prepare(position as u64, &next, next.len())?;
            assert_eq!(actual.hashes, expected.hashes);
            assert!(resumed.commit(&expected, 1).is_err());
            assert!(full.commit(&actual, 1).is_err());
            resumed.commit(&actual, 2)?;
            // The lookback a snapshot records rebuilds the same history.
            assert_eq!(full.lookback(), recent);
            let rebuilt = super::EngramHistory::from_recent(2, full.position(), &full.lookback())?;
            assert_eq!(rebuilt.prepare(position as u64, &next, next.len())?.hashes, expected.hashes);
            if position < tokens.len() {
                let step = full.prepare(position as u64, &tokens[position..position + 1], 1)?;
                full.commit(&step, 1)?;
            }
        }
        assert!(super::EngramHistory::from_recent(2, 1000, &[Some(1); 2]).is_err());
        assert!(super::EngramHistory::from_recent(2, 1, &[Some(1); 3]).is_err());
        assert!(super::EngramHistory::from_recent(2, 3, &[Some(super::ENGRAM_COMPRESSED_VOCAB); 3]).is_err());
        let long = super::EngramHistory::from_recent(2, 1048576, &[Some(1), None, Some(3)])?;
        assert_eq!(long.position(), 1048576);
        Ok(())
    }

    #[test]
    fn fork_preserves_image_barriers_but_rejects_original_batches() -> super::Result<()> {
        let mut history = super::EngramHistory::new(0)?;
        let batch = history.prepare(0, &[Some(12), None, Some(34)], 3)?;
        history.commit(&batch, 3)?;
        let pending = history.prepare(3, &[Some(56), Some(78)], 2)?;
        let mut fork = history.fork()?;
        let own = fork.prepare(3, &[Some(56), Some(78)], 2)?;
        assert_eq!(pending.hashes, own.hashes);
        assert!(fork.commit(&pending, 1).is_err());
        assert!(history.commit(&own, 1).is_err());
        fork.commit(&own, 1)?;
        assert_eq!(fork.position(), 4);
        assert_eq!(history.position(), 3);
        Ok(())
    }
    use super::*;
    #[test]
    fn prefill_lookahead_matches_sequential_hashes_without_early_acceptance() -> Result<()> {
        for width in [1, 3, 64, 65, 128, 2048] {
            let tokens = (0..width * 3 + 1).map(|i| {
                if i % 67 == 0 { None } else { Some((i * 29 % 99092) as u32) }
            }).collect::<Vec<_>>();
            let mut history = EngramHistory::new(2)?;
            let full = history.prepare(0, &tokens, tokens.len())?;
            let mut cursor = history.prefill_cursor();
            let mut batches = Vec::new();
            for chunk in tokens.chunks(width) {
                let start = cursor.history().position();
                let batch = cursor.history().prepare(start, chunk, width)?;
                assert_eq!(batch.hashes(), &full.hashes()[start as usize..start as usize + chunk.len()]);
                cursor.advance_full(&batch)?;
                batches.push(batch);
                assert_eq!(history.position(), 0);
            }
            assert!(history.commit(&batches[1], batches[1].tokens.len()).is_err());
            for batch in &batches { history.commit(batch, batch.tokens.len())?; }
            assert_eq!(history.position(), tokens.len() as u64);
            let next = [Some(42)];
            assert_eq!(history.prepare(history.position(), &next, 1)?.hashes(),
                cursor.history().prepare(history.position(), &next, 1)?.hashes());
        }
        Ok(())
    }
    #[test]
    fn lookahead_rejects_partial_or_divergent_predecessors_and_foreign_history() -> Result<()> {
        for accepted in [0, 1, 2] {
            let mut history = EngramHistory::new(2)?;
            let mut cursor = history.prefill_cursor();
            let first = cursor.history().prepare(0, &[Some(1), Some(2)], 2)?;
            cursor.advance_full(&first)?;
            let second = cursor.history().prepare(2, &[Some(3)], 1)?;
            let alternate = history.prepare(0, &[Some(8), Some(9)], 2)?;
            history.commit(&alternate, accepted)?;
            // Full alternate acceptance has the same generation and position,
            // so the predecessor-context check is essential in this case.
            assert!(history.commit(&second, 1).is_err());
            let mut foreign = EngramHistory::new(2)?;
            assert!(foreign.commit(&first, 2).is_err());
            assert!(cursor.advance_full(&first).is_err());
        }
        Ok(())
    }
    #[test]
    fn column_ranges_are_contiguous_and_cover_every_row() {
        for layer in 0..2 {
            let mut next = 0u64;
            for head in 0..super::ENGRAM_HEADS {
                let (start, end) = super::engram_column_range(layer, head).unwrap();
                assert_eq!(start, next, "layer {layer} head {head} start");
                assert!(end > start);
                assert_eq!(super::engram_column_for_row(layer, start), Some(layer * 24 + head));
                assert_eq!(super::engram_column_for_row(layer, end - 1), Some(layer * 24 + head));
                next = end;
            }
            assert_eq!(next, ENGRAM_ROWS[layer]);
            assert_eq!(super::engram_column_for_row(layer, next), None);
            assert!(super::engram_column_range(layer, 24).is_none());
        }
        assert!(super::engram_column_range(2, 0).is_none());
    }
    #[test]
    fn the_even_column_map_splits_48_columns_by_host_count() {
        use super::{EngramColumnMap, ENGRAM_COLUMNS};
        for hosts in [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 48] {
            let map = EngramColumnMap::even(hosts).unwrap();
            assert_eq!(map.hosts(), hosts);
            let counts: Vec<usize> = (0..hosts).map(|host| map.columns_of(host).len()).collect();
            assert_eq!(counts.iter().sum::<usize>(), ENGRAM_COLUMNS);
            // The basis: 48 / hosts each (the remainder spread one per host).
            assert!(counts.iter().all(|&count| count == ENGRAM_COLUMNS / hosts
                || count == ENGRAM_COLUMNS / hosts + 1), "{hosts}: {counts:?}");
        }
        // Two hosts: 24 columns each, 12 heads of each layer.
        let two = EngramColumnMap::even(2).unwrap();
        assert_eq!(two.columns_of(0), (0..12).chain(24..36).collect::<Vec<_>>());
        // Six hosts reproduce the old compiled 6 x (4 heads x 2 layers) layout.
        let six = EngramColumnMap::even(6).unwrap();
        for column in 0..ENGRAM_COLUMNS {
            assert_eq!(six.owner(column), Some((column % 24) / 4), "column {column}");
        }
        let (start, _) = super::engram_column_range(1, 23).unwrap();
        assert_eq!(six.owner_of_row(1, start), Some(5));
        assert!(EngramColumnMap::even(0).is_err());
        assert!(EngramColumnMap::even(49).is_err());
    }
    #[test]
    fn the_column_map_parses_even_and_explicit_spellings_and_refuses_bad_ones() {
        use super::EngramColumnMap;
        assert_eq!(EngramColumnMap::parse(" even:2 ").unwrap(), EngramColumnMap::even(2).unwrap());
        let explicit: Vec<String> = (0..48).map(|column| if column < 40 { "0".into() } else { "1".into() }).collect();
        let map = EngramColumnMap::parse(&explicit.join(",")).unwrap();
        assert_eq!(map.hosts(), 2);
        assert_eq!(map.columns_of(1), (40..48).collect::<Vec<_>>());
        for bad in ["", "even:", "even:x", "even:0", "0,1", "a,b",
            &(0..48).map(|_| "1").collect::<Vec<_>>().join(",")] {
            assert!(EngramColumnMap::parse(bad).is_err(), "`{bad}` must be refused");
        }
    }
    #[test]
    fn official_prime_ranges_match_checkpoint_rows() {
        for (layer, rows) in primes().iter().zip(ENGRAM_ROWS) {
            assert_eq!(layer.iter().sum::<u64>(), rows);
        }
    }
    #[test]
    fn chunking_acceptance_images_and_request_reuse_preserve_history() -> Result<()> {
        let tokens = [Some(17), Some(42), None, Some(99), Some(7), Some(31)];
        let mut history = EngramHistory::new(2)?;
        let full = history.prepare(0, &tokens, 16)?;
        let first = history.prepare(0, &tokens[..2], 16)?;
        history.commit(&first, 1)?;
        assert!(history.commit(&first, 1).is_err());
        let tail = history.prepare(1, &tokens[1..], 16)?;
        assert_eq!(&full.hashes()[1..], tail.hashes());
        let mut unrelated = EngramHistory::new(2)?;
        let foreign = unrelated.prepare(0, &tokens, 16)?;
        assert!(history.commit(&foreign, 1).is_err());
        let after_image = unrelated.prepare(0, &[Some(99)], 16)?;
        assert_eq!(full.hashes()[3], after_image.hashes()[0]);
        unrelated.commit(&after_image, 0)?;
        assert_eq!(unrelated.position(), 0);
        assert!(unrelated.commit(&after_image, 0).is_err());
        assert_eq!(full.prefetch_rows(0)?.len(), 5 * 24);
        assert_eq!(full.is_image(2), Some(true));
        assert!(history.prepare(0, &[], 16).is_err());
        assert!(history.prepare(1, &[Some(99092)], 16).is_err());
        Ok(())
    }
}
