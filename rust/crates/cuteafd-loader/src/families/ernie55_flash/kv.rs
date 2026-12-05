//! ERNIE 5.5 Flash KV admission: every cache term the coordinator holds, in
//! bytes, from the parsed configuration and the physical layouts.
//!
//! | Cache | Kind | Launch key | Bytes |
//! |---|---|---|---|
//! | MLA-DSA records (6 layers) | [`MlaKvLayout`] | `MLA_KV_CACHE` | FP8 656 B, BF16 1152 B, integer 672/608/416/352 B per token per layer |
//! | DSA indexer keys (6 layers) | fixed | none | 128 E4M3 + one FP32 scale = 132 B per token per layer |
//! | HCA compressed pool (37 layers) | fixed | none | 584 B records (576 payload + 8 scale), 2 per 256-token page padded to 1,728 B |
//! | HCA SWA-128 rings (37 layers) | fixed | none | 128 x 584 B per layer per slot |
//! | HCA compressor pending planes (37 layers) | fixed | none | 2 x 256 x 512 x FP32 = 1 MiB per layer per slot |
//! | dSpark context rings (3 stages) | [`DsparkRingKvLayout`] | `DRAFT_KV_CACHE` | 128 x 528 B per stage per slot, FP8 only |
//!
//! The HCA record and page are b12x `dsv4_compressor` at `H=4096, C=128`
//! (`_cute.py` `PAYLOAD_BYTES`/`SCALE_BYTES`/`main_page_bytes`), the same
//! contract DeepSeek V4 keeps fixed. Per-slot state is charged for every state
//! slot the decode program can admit, never at the default concurrency.
use cuteafd_core::{DsparkRingKvLayout, KvFormatError, KvFormatSet, MlaKvLayout};

use super::config::Ernie55FlashConfig;

/// HCA record payload: 448 E4M3 latent + 64 BF16 RoPE dims.
pub const HCA_PAYLOAD_BYTES: usize = 576;
/// HCA record scales: 8 bytes per record.
pub const HCA_SCALE_BYTES: usize = 8;
/// One HCA compressed record.
pub const HCA_RECORD_BYTES: usize = HCA_PAYLOAD_BYTES + HCA_SCALE_BYTES;
/// Source tokens per HCA page (`SOURCE_PAGE`).
pub const HCA_SOURCE_PAGE: usize = 256;
/// One DSA indexer key: 128 E4M3 dims and one FP32 scale.
pub const INDEXER_KEY_BYTES: usize = 128 + 4;
/// Compressor pending planes per HCA layer and slot: KV and gate.
pub const PENDING_PLANES: usize = 2;
/// Logical KV unit: one HCA source page (a multiple of every record page).
pub const UNIT_TOKENS: u64 = HCA_SOURCE_PAGE as u64;
/// Rows of one dSpark stage's committed context ring (`v41_dspark_attention`).
pub const DSPARK_RING_ROWS: usize = DsparkRingKvLayout::ROWS;
/// Maximum admitted live state slots; serving allocates the concurrency-sized subset.
pub const SLOT_CAPACITY: u64 = cuteafd_core::concurrency::MAX_CONCURRENCY;

/// One padded HCA page: `ceil(rows x 584 / 576) x 576` over `256 / ratio` records.
pub const fn hca_page_bytes(ratio: usize) -> usize {
    let rows = HCA_SOURCE_PAGE / ratio;
    (rows * HCA_RECORD_BYTES).div_ceil(HCA_PAYLOAD_BYTES) * HCA_PAYLOAD_BYTES
}

/// The physical layouts of the two selectable ERNIE caches. HCA has no key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvFormats {
    pub mla: MlaKvLayout,
    pub draft: DsparkRingKvLayout,
}

impl KvFormats {
    /// Family defaults: i8 MLA records (BF16 RoPE) and FP8 dSpark rings.
    pub const DEFAULT: Self = Self { mla: MlaKvLayout::I8, draft: DsparkRingKvLayout::Fp8 };

    /// Resolve a launch's logical choices: the MLA latent from the MLA cache
    /// and the dSpark rings from the drafter cache. A BF16 drafter ring has no
    /// layout (`v41_dspark_attention` reads FP8 only) and fails closed.
    pub fn resolve(set: &KvFormatSet) -> Result<Self, KvFormatError> {
        Self::resolve_with_native(set, false)
    }

    /// Private capability resolution: caller must prove the selected image's
    /// typed writer/reader support. Public launch retains FP8 only.
    pub fn resolve_with_native(set: &KvFormatSet, bf16_available: bool) -> Result<Self, KvFormatError> {
        Ok(Self { mla: set.mla(Self::DEFAULT.mla)?, draft: set.dspark_ring_with(Self::DEFAULT.draft, bf16_available)? })
    }
}

/// Exported writer and reader for one resident MLA owner. The KV-A projection
/// stride follows physical checkpoint storage independently of the cache record.
pub fn mla_program_names(format: MlaKvLayout, stride: usize) -> [String; 2] {
    let tag = format.program_tag();
    let suffix = if stride == 640 { "_s640" } else { "" };
    [format!("ernie55_mla_rank_pack_{tag}{suffix}"), format!("ernie55_mla_attention_{tag}")]
}

/// Exact KV bytes of one coordinator GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvAdmission {
    /// Rank owning every second 256-token MLA/index page. Layer placement uses whole pages.
    pub context_rank: Option<usize>,
    /// MLA-DSA layers with a physical cache bank on this GPU.
    pub owned_mla_layers: usize,
    /// HCA layers (replicated on every coordinator GPU).
    pub hca_layers: usize,
    pub hca_ratio: usize,
    pub sliding_window: usize,
    pub head_dim: usize,
    /// dSpark stages whose rings this GPU holds (0 without the drafter).
    pub dspark_stages: usize,
    pub formats: KvFormats,
}

impl KvAdmission {
    pub fn new(cfg: &Ernie55FlashConfig, gpu: usize, gpus: usize, drafter: bool, formats: KvFormats) -> Self {
        Self::for_rank(cfg, gpu, gpus, drafter, formats, false)
    }

    pub fn for_rank(cfg: &Ernie55FlashConfig, gpu: usize, gpus: usize, drafter: bool,
        formats: KvFormats, context: bool) -> Self {
        let context_rank = context.then_some(gpu);
        Self {
            context_rank,
            owned_mla_layers: cfg.mla_layers().into_iter()
                .filter(|&layer| context || cfg.mla_owner(layer, gpus) == Some(gpu)).count(),
            hca_layers: cfg.hca_layers().len(),
            hca_ratio: super::config::HCA_RATIO as usize,
            sliding_window: cfg.sliding_window,
            head_dim: cfg.head_dim,
            dspark_stages: if drafter { cfg.dspark_stages() } else { 0 },
            formats,
        }
    }

    /// Tokens from a global physical extent that have a record on this rank.
    fn mla_tokens(&self, tokens: u64) -> u64 {
        let Some(rank) = self.context_rank else { return tokens };
        let (pairs, tail) = (tokens / (2 * UNIT_TOKENS), tokens % (2 * UNIT_TOKENS));
        pairs * UNIT_TOKENS + tail.saturating_sub(rank as u64 * UNIT_TOKENS).min(UNIT_TOKENS)
    }

    /// MLA-DSA records over `tokens`.
    pub fn mla_bytes(&self, tokens: u64) -> u64 {
        self.owned_mla_layers as u64 * self.formats.mla.record_bytes() as u64 * self.mla_tokens(tokens)
    }

    /// DSA indexer keys over `tokens`.
    pub fn indexer_bytes(&self, tokens: u64) -> u64 {
        self.owned_mla_layers as u64 * INDEXER_KEY_BYTES as u64 * self.mla_tokens(tokens)
    }

    /// Padded HCA pages over `tokens` (whole pages).
    pub fn hca_bytes(&self, tokens: u64) -> u64 {
        self.hca_layers as u64 * hca_page_bytes(self.hca_ratio) as u64 * tokens.div_ceil(HCA_SOURCE_PAGE as u64)
    }

    /// Physical bytes of one global page on this rank.
    pub fn page_bytes(&self, page: usize) -> u64 {
        let hca = self.hca_bytes(UNIT_TOKENS);
        if self.context_rank.is_some_and(|rank| rank != page % 2) { return hca; }
        hca + self.owned_mla_layers as u64 * UNIT_TOKENS
            * (self.formats.mla.record_bytes() + INDEXER_KEY_BYTES) as u64
    }

    /// Admission grows both parity halves together; the logical prefix page is always 256 tokens.
    pub fn pool_unit_tokens(&self) -> u64 {
        if self.context_rank.is_some() { 2 * UNIT_TOKENS } else { UNIT_TOKENS }
    }

    /// Average bytes per page over a complete parity pair.
    pub fn unit_bytes(&self) -> u64 { (self.page_bytes(0) + self.page_bytes(1)) / 2 }

    /// Pool bytes for the entire global extent, including an odd last page.
    pub fn pool_bytes(&self, tokens: u64) -> u64 {
        let tokens = tokens.div_ceil(UNIT_TOKENS) * UNIT_TOKENS;
        self.mla_bytes(tokens) + self.indexer_bytes(tokens) + self.hca_bytes(tokens)
    }

    /// The largest whole-page pool fitting this rank, before allocator rounding.
    pub fn pool_tokens_in(&self, bytes: u64) -> u64 {
        let pair = self.page_bytes(0) + self.page_bytes(1);
        let pages = 2 * (bytes / pair) + u64::from(bytes % pair >= self.page_bytes(0));
        pages * UNIT_TOKENS
    }

    /// HCA SWA ring bytes per slot.
    pub fn swa_ring_bytes(&self) -> u64 {
        (self.hca_layers * self.sliding_window * HCA_RECORD_BYTES) as u64
    }

    /// HCA compressor pending planes per slot.
    pub fn pending_bytes(&self) -> u64 {
        (self.hca_layers * PENDING_PLANES * HCA_SOURCE_PAGE * self.head_dim * 4) as u64
    }

    /// dSpark context rings per slot.
    pub fn dspark_ring_bytes(&self) -> u64 {
        self.formats.draft.rank_ring_bytes(self.dspark_stages, 1).expect("validated ERNIE stage count") as u64
    }

    /// Every per-slot term.
    pub fn slot_bytes(&self) -> u64 { self.swa_ring_bytes() + self.pending_bytes() + self.dspark_ring_bytes() }
}
