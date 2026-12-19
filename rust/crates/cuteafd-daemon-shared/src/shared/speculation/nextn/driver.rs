//! Batched NextN catch-up and host-selected drafts. Families provide record and forward launches.
use super::{Chain, Hidden, NextnCache, PageOrder, Row, Update};
use anyhow::{ensure, Context, Result};

/// Where an update's target hidden rows are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// The prefill capture (`capture` plane), row `n` = chunk row `n`.
    Prefill,
    /// The decode workspace's final-normed rows of the last verify, row `n` = step row `n`.
    Verify,
}

/// One sequence's canonical catch-up: target rows `start..start + tokens.len()` (their input
/// tokens), whose hidden rows begin at row `first` of the source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Catchup {
    pub slot: usize,
    pub start: usize,
    pub tokens: Vec<u32>,
    pub first: usize,
}

/// One sequence's chain: `depth` drafts after `anchor` at the committed frontier `frontier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Propose {
    pub slot: usize,
    pub frontier: usize,
    pub anchor: u32,
    pub depth: usize,
}

/// Split catch-ups into launches of at most `capacity` rows, sequences whole when they fit
/// and long ones (a prefill chunk) in consecutive blocks: `(catchup index, offset, rows)`.
pub fn blocks(catchups: &[Catchup], capacity: usize) -> Vec<Vec<(usize, usize, usize)>> {
    let mut out: Vec<Vec<(usize, usize, usize)>> = Vec::new();
    let mut open: Vec<(usize, usize, usize)> = Vec::new();
    let mut rows = 0;
    for (index, c) in catchups.iter().enumerate() {
        for offset in (0..c.tokens.len()).step_by(capacity) {
            let n = capacity.min(c.tokens.len() - offset);
            if rows + n > capacity {
                out.push(std::mem::take(&mut open));
                rows = 0;
            }
            open.push((index, offset, n));
            rows += n;
        }
    }
    if !open.is_empty() {
        out.push(open);
    }
    out
}

/// One launch row's hidden input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    Sidecar(u32),
    /// Row of the source plane.
    Source(usize),
    /// Row of the previous step's features (`x` after `final_layernorm`).
    Feedback(usize),
}

/// The launch rows' hidden inputs as copies `(first input, destination row, rows)`: adjacent
/// rows of one plane move together, so a prefill block is one copy.
pub fn gather(inputs: &[Input]) -> Vec<(Input, usize, usize)> {
    let mut copies: Vec<(Input, usize, usize)> = Vec::new();
    for (index, &input) in inputs.iter().enumerate() {
        if let Some((first, _, count)) = copies.last_mut() {
            let next = match *first {
                Input::Source(n) => Some(Input::Source(n + *count)),
                Input::Feedback(n) => Some(Input::Feedback(n + *count)),
                Input::Sidecar(_) => None,
            };
            if next == Some(input) {
                *count += 1;
                continue;
            }
        }
        copies.push((input, index, 1));
    }
    copies
}

/// Run `catchups` in launches of at most `capacity` rows. `launch` takes the record rows with
/// their attention pages, each row's hidden input, and the pending rows `(page, source row)`
/// whose hidden follows into the sidecars. A sequence at frontier 0 starts a fresh cache; a
/// failed launch publishes nothing.
#[allow(clippy::type_complexity)]
pub fn catch_up<O: PageOrder>(
    cache: &NextnCache<O>,
    catchups: &[Catchup],
    capacity: usize,
    launch: &mut dyn FnMut(&[(Row, &[i32])], &[Input], &[(u32, usize)]) -> Result<()>,
) -> Result<()> {
    for c in catchups.iter().filter(|c| c.start == 0) {
        let fresh = cache.table().frontier(c.slot).ok() == Some(0);
        if !fresh {
            cache.reset(c.slot)?;
        }
    }
    for block in blocks(catchups, capacity) {
        let mut planned: Vec<(Update, usize)> = Vec::with_capacity(block.len());
        let result = (|| -> Result<()> {
            for &(index, offset, rows) in &block {
                let c = &catchups[index];
                let update = cache.table().update(
                    c.slot,
                    c.start + offset,
                    &c.tokens[offset..offset + rows],
                )?;
                planned.push((update, c.first + offset));
            }
            let rows: Vec<(Row, &[i32])> = planned
                .iter()
                .flat_map(|(u, _)| u.rows.iter().map(move |row| (*row, u.pages.as_slice())))
                .collect();
            let inputs: Vec<Input> = planned
                .iter()
                .flat_map(|(u, first)| {
                    u.rows.iter().map(move |row| match row.hidden {
                        Hidden::Sidecar(page) => Input::Sidecar(page),
                        Hidden::Target(n) => Input::Source(first + n),
                        Hidden::Feedback => unreachable!("updates never read feedback"),
                    })
                })
                .collect();
            let pending: Vec<(u32, usize)> = planned
                .iter()
                .map(|(u, first)| (u.pending.page, first + u.pending.source))
                .collect();
            launch(&rows, &inputs, &pending)
        })();
        let ok = result.is_ok();
        for (update, _) in planned {
            cache.table().finish(update, ok)?;
        }
        result?;
    }
    Ok(())
}

/// Draft every proposal's chain, step by step across sequences; `forward` runs one step (a row
/// per live chain) and returns a token per row. Every chain's provisional rows are rolled back
/// before returning, on success or error.
#[allow(clippy::type_complexity)]
pub fn draft_chains<O: PageOrder>(
    cache: &NextnCache<O>,
    proposals: &[Propose],
    forward: &mut dyn FnMut(&[(Row, &[i32])], &[Input]) -> Result<Vec<u32>>,
) -> Result<Vec<Vec<u32>>> {
    let mut out = vec![Vec::new(); proposals.len()];
    let mut chains: Vec<(usize, Chain)> = Vec::new();
    let result = (|| -> Result<()> {
        for (index, p) in proposals.iter().enumerate().filter(|(_, p)| p.depth > 0) {
            chains.push((
                index,
                cache.table().chain(p.slot, p.frontier, p.anchor, p.depth)?,
            ));
        }
        let depth = chains.iter().map(|(_, c)| c.depth()).max().unwrap_or(0);
        // Row of each chain in the previous step (its feedback row).
        let mut previous: Vec<Option<usize>> = vec![None; chains.len()];
        for step in 0..depth {
            let mut rows: Vec<(Row, &[i32])> = Vec::new();
            let mut inputs = Vec::new();
            let mut live = Vec::new();
            for (k, (index, chain)) in chains
                .iter()
                .enumerate()
                .filter(|(_, (_, c))| c.depth() > step)
            {
                let row = if step == 0 {
                    chain.first
                } else {
                    chain.row(step, *out[*index].last().context("chain token")?)?
                };
                inputs.push(match row.hidden {
                    Hidden::Sidecar(page) => Input::Sidecar(page),
                    Hidden::Feedback => {
                        Input::Feedback(previous[k].context("NextN feedback without a step")?)
                    }
                    Hidden::Target(_) => unreachable!("chains never read target rows"),
                });
                rows.push((row, chain.pages.as_slice()));
                live.push(k);
            }
            let tokens = forward(&rows, &inputs)?;
            ensure!(
                tokens.len() == live.len(),
                "NextN selection differs from its rows"
            );
            for (row, (&k, token)) in live.iter().zip(tokens).enumerate() {
                out[chains[k].0].push(token);
                previous[k] = Some(row);
            }
        }
        Ok(())
    })();
    let mut table = cache.table();
    for (_, chain) in chains {
        table.rewind(chain)?;
    }
    result.map(|()| out)
}
