//! Ordinary text-only resident execution for the shared continuous scheduler.
use super::super::cache::{Placement, TargetPrefix};
use super::{PairExecutor, startup};
use crate::shared::{
    prefill_packing::{self, Limits, MemberOutcome},
    prefill_pipeline::{Unit, UnitSegment, sequence_units},
    prefix::{CudaCopyEngine, PrefixArgs, Toggle},
    probe::{self, ProbeRef, ScoreLogits},
    qwen::scheduler::{self, Backend},
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{Context, Result, ensure};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, MediaKeys, RequestMedia},
    prefix::{PrefixCache, RefPagePool},
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader::families::ernie55_flash::fit::Fit;
use std::{cell::RefCell, path::Path};

#[derive(Default)]
pub(crate) struct NoDraft;
impl scheduler::DraftState for NoDraft {
    fn pending_rows(&self) -> usize {
        0
    }
    fn close(&mut self, _: u32) {}
}

pub(crate) struct ResidentBackend<'e, 'w, 'a> {
    pair: RefCell<&'e mut PairExecutor<'w, 'a>>,
    fit: &'e Fit,
    library: &'a NativeLibrary,
    profile: RefCell<[f64; 2]>,
}
impl<'e, 'w, 'a> ResidentBackend<'e, 'w, 'a> {
    pub(crate) fn new(pair: &'e mut PairExecutor<'w, 'a>, fit: &'e Fit) -> Self {
        let library = pair.ranks[0].stream.device.library;
        Self {
            pair: RefCell::new(pair),
            fit,
            library,
            profile: RefCell::default(),
        }
    }
    fn units(&self, span: usize, scoring: bool) -> Result<Vec<Unit>> {
        let pair = self.pair.borrow();
        let rank = &pair.ranks[0];
        let limits = rank.batch_limits();
        // The selected-row plane is narrower than ordinary prefill staging.
        let width = if scoring {
            limits.head_rows
        } else {
            limits.rows
        };
        if scoring && !width.is_multiple_of(64) {
            // Decode/head capacity may be as small as one row and need not
            // have the physical alignment of a prefill staging unit.
            ensure!(
                span > 0 && width > 0,
                "ERNIE scoring requires nonempty units"
            );
            return Ok((0..span)
                .step_by(width)
                .enumerate()
                .map(|(index, start)| Unit {
                    index,
                    sequence: 0,
                    segments: Vec::new(),
                    rows: start..span.min(start + width),
                    layers: 0..limits.layers,
                    slot: index % rank.ordinary.len(),
                    barrier: false,
                })
                .collect());
        }
        sequence_units(span, width, rank.ordinary.len(), limits.layers)
    }
    fn limits(&self) -> Limits {
        let geometry = self.geometry();
        Limits {
            rows: geometry.prefill_rows,
            chunk_rows: geometry.prefill_rows,
            max_context: geometry.max_context,
            taps: None,
        }
    }
}
impl<'a> Backend<'a> for ResidentBackend<'_, '_, 'a> {
    type Placement = Placement;
    type Draft = NoDraft;
    type History = ();
    type Coordinates = ();
    type Meta = ();
    type Encoder = crate::shared::qwen::Encoder;
    type Prefix = TargetPrefix<'a>;

    fn geometry(&self) -> scheduler::Geometry {
        let pair = self.pair.borrow();
        let limits = pair.ranks[0].batch_limits();
        scheduler::Geometry {
            family: "ernie55_flash",
            vocab_size: limits.vocab,
            max_context: limits.context,
            slots: limits.slots,
            decode_rows: limits.head_rows,
            prefill_rows: limits.rows,
        }
    }
    fn library(&self) -> &'a NativeLibrary {
        self.library
    }
    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }
    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        let pair = self.pair.borrow();
        startup::selector_ready(
            selector,
            &pair.ranks.each_ref().map(|r| r.stream.device.id),
            &self.fit.selector,
        )
    }
    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        _: usize,
    ) -> Result<(Self::Prefix, PrefixCache<CudaCopyEngine<'a>>)> {
        ensure!(
            args.prefix_partial == Toggle::Off,
            "ERNIE needs exact prefix frontiers"
        );
        ensure!(
            !args.host_cache_bytes.enabled(),
            "ERNIE resident fit has no host prefix pool"
        );
        let pair = self.pair.borrow();
        Ok((
            pair.prefix(),
            startup::serving_cache(
                &pair,
                self.fit,
                args.prefix_cache_entries,
                args.prefix_cache_min_tokens,
            )?,
        ))
    }
    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
    ) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        ensure!(
            job.media.is_empty() && job.image_groups.is_empty() && job.audio.is_empty(),
            "ERNIE resident target accepts text only"
        );
        let cfg = self.pair.borrow().ranks[0].cfg;
        let keys = MediaKeys::new(&tokens, u32::try_from(cfg.vocab)?, &[])?;
        let media = RequestMedia::new(vec![], cfg.hidden, tokens.len())?;
        Ok((scheduler::Prompt { job, tokens, keys }, media, vec![]))
    }
    fn probe_features(
        &self,
        prompt: &scheduler::Prompt,
        _: &mut RequestMedia,
        _: &mut EmbeddingCache,
        _: &Path,
    ) -> Result<()> {
        ensure!(
            prompt
                .job
                .probe
                .as_ref()
                .is_none_or(|p| !p.spec.feature_scoring()),
            "ERNIE text-only feature probe"
        );
        Ok(())
    }
    fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> {
        Ok(())
    }
    fn placement(&self, units: Vec<u32>, slot: i32) -> Placement {
        Placement {
            units,
            slot: slot as usize,
            len: 0,
            state_len: 0,
            pending: false,
        }
    }
    fn bind_request(
        &self,
        p: &mut Placement,
        _: (),
        _: RequestMedia,
        _: &[u32],
        resume: usize,
    ) -> Result<()> {
        ensure!(
            p.state_len == resume && !p.pending,
            "ERNIE restored prefix frontier differs"
        );
        Ok(())
    }
    fn history(&self, _: &Placement) {}
    fn require_live(&self) -> Result<()> {
        self.pair.borrow().require_live()
    }
    fn log_table_stats(&self, _: &str) {}
    fn prefill_device(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        rows: usize,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        let units = self.units(tokens.len(), false)?;
        // SAFETY: scheduler owns admitted pages and passes its post-COW pool.
        unsafe {
            self.pair
                .borrow_mut()
                .prefill_direct(p, tokens, rows, &units, pool)
        }
    }
    fn streamed_prefill_scoring(&self) -> bool {
        true
    }
    fn prefill_scoring(
        &self,
        p: &mut Placement,
        tokens: &[u32],
        rows: usize,
        position: usize,
        probe: &ProbeRef,
        pool: &RefPagePool,
    ) -> Result<Option<ScoreLogits>> {
        if rows <= 1 {
            return Ok(self
                .prefill_device(p, tokens, rows, pool)?
                .map(ScoreLogits::Device));
        }
        let units = self.units(tokens.len(), true)?;
        let library = self.library();
        let mut offset = 0;
        // SAFETY: scheduler owns the admitted placement. Each head is consumed on its rank stream.
        let outcomes = unsafe {
            self.pair.borrow_mut().prefill_members(
                &mut [p],
                &[tokens],
                &[rows],
                &units,
                pool,
                &mut |_, head| {
                    let result = probe::ScoringRows {
                        consumer: probe,
                        position,
                    }
                    .record(library, offset, &head);
                    offset += head.rows;
                    Ok(result)
                },
            )?
        };
        for outcome in outcomes {
            outcome?;
        }
        ensure!(offset == rows, "ERNIE scoring coverage differs");
        Ok(Some(ScoreLogits::Recorded))
    }
    fn packed_limits(&self) -> Option<Limits> {
        Some(self.limits())
    }
    fn prefill_packed(
        &self,
        sequences: &mut [scheduler::PrefillSeq<'_, Placement, NoDraft>],
        pool: &RefPagePool,
        consume: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        let segments = prefill_packing::plan(
            &sequences
                .iter()
                .map(|s| (s.start, s.tokens.len()))
                .collect::<Vec<_>>(),
            &self.limits(),
        )?;
        let rows = segments
            .last()
            .context("empty ERNIE packed prefill")?
            .end_row();
        let mut unit = Unit {
            index: 0,
            sequence: 0,
            segments: Vec::new(),
            rows: 0..rows,
            layers: 0..self.pair.borrow().ranks[0].cfg.layers,
            slot: 0,
            barrier: false,
        };
        let mut placements = Vec::new();
        let mut sources = Vec::new();
        for (i, (seq, segment)) in sequences.iter_mut().zip(segments).enumerate() {
            ensure!(
                !seq.neural && seq.placement.len == seq.start,
                "ERNIE packed ordinary frontier"
            );
            unit.segments.push(UnitSegment {
                sequence: i,
                rows: segment.first..segment.end_row(),
                tokens: seq.start..seq.start + seq.tokens.len(),
                prompt_end: true,
                snapshot: false,
                head: true,
            });
            sources.push(seq.tokens);
            placements.push(&mut *seq.placement);
        }
        let heads = vec![1; placements.len()];
        // SAFETY: scheduler supplies disjoint, bound placements after page admission/COW.
        unsafe {
            self.pair.borrow_mut().prefill_members(
                &mut placements,
                &sources,
                &heads,
                &[unit],
                pool,
                consume,
            )
        }
    }
    fn verify_device(
        &self,
        seq: &mut [(&mut Placement, &[u32])],
        speculative: bool,
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(
            !speculative,
            "ERNIE resident verify supports ordinary decode"
        );
        // SAFETY: scheduler admitted each writable target slot and retains the receipt through accept.
        unsafe { self.pair.borrow_mut().verify_resident(seq, pool).map(Some) }
    }
    fn score_device(
        &self,
        seq: &mut [(&mut Placement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        // SAFETY: scheduler owns the admitted placements through publication.
        unsafe { self.pair.borrow_mut().score_resident(seq, pool).map(Some) }
    }
    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize {
        rows
    }
    fn verify_attention_trace(
        &self,
        _: &[Vec<usize>],
        rows: usize,
    ) -> crate::shared::speculation_trace::Deferred {
        crate::shared::speculation_trace::Deferred::new(
            move || serde_json::json!({"kind":"ernie55_resident", "rows":rows}),
        )
    }
    fn prefill_draft(
        &self,
        _: &Placement,
        _: usize,
        _: &[u32],
        _: Option<u32>,
        _: &mut NoDraft,
    ) -> Result<()> {
        anyhow::bail!("ERNIE resident target has no drafter")
    }
    fn draft(
        &self,
        _: &mut [scheduler::DraftSeq<'_, Placement, NoDraft>],
        _: &mut scheduler::DraftTiming,
        _: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        anyhow::bail!("ERNIE resident target has no drafter")
    }
    fn accept(
        &self,
        verified: &mut [scheduler::Verified<'_, Placement, NoDraft, ()>],
        speculative: bool,
    ) -> Result<()> {
        ensure!(
            !speculative,
            "ERNIE resident accept supports ordinary decode"
        );
        self.pair.borrow_mut().accept(verified)
    }
    fn cancel(&self, _: &Placement) -> Result<()> {
        self.pair.borrow_mut().cancel()
    }
}
