//! Grow a decode batch by one freshly restored request per step. At width W
//! the oldest request consumes continuation token W-1 and the newest token 0.
use super::*;

fn segments(frontier: usize, width: usize) -> Vec<UnitSegment> {
    (0..width)
        .map(|row| {
            let pos = frontier + (width - 1 - row);
            UnitSegment {
                sequence: row,
                rows: row..row + 1,
                tokens: pos..pos + 1,
                prompt_end: false,
                snapshot: false,
                head: false,
            }
        })
        .collect()
}

fn compare<'a>(
    kind: &str,
    width: usize,
    actual: &[u8],
    expected: impl ExactSizeIterator<Item = &'a Vec<u8>>,
) -> Result<()> {
    const ROW: usize = 128000 * 4;
    ensure!(
        actual.len() == width * ROW && expected.len() == width,
        "LFM3 {kind} extent differs at width {width}"
    );
    for (row, (got, want)) in actual.chunks_exact(ROW).zip(expected).enumerate() {
        ensure!(
            got == want.as_slice(),
            "LFM3 {kind} differs from singleton at width {width}, row {row}"
        );
    }
    Ok(())
}

pub(super) fn check(
    engine: &Engine<'_>,
    prefix: &Prefix<'_>,
    pool: &mut RefPagePool,
    source: &Placement,
    input: &[u32],
    direct: &[Vec<u8>],
) -> Result<usize> {
    let frontier = source.len - input.len();
    let rank = &engine.ranks[0];
    let cache = &rank.cache.layout;
    let mut lanes = Vec::with_capacity(input.len());
    let mut checked = 0;
    for width in 1..=input.len() {
        let fork = pool.fork(
            &source.pages,
            frontier,
            (frontier + input.len()).div_ceil(64),
        )?;
        if let Some(copy) = fork.copy {
            prefix.copy_rows(copy).map_err(anyhow::Error::from_boxed)?;
        }
        // Slots 0 and 1 hold the original singleton and restored full-width check.
        let mut lane = Placement {
            pages: fork.pages,
            slot: width + 1,
            len: 0,
        };
        prefix.bind(&mut lane).map_err(anyhow::Error::from_boxed)?;
        prefix
            .restore(Some(MarkSlot(0)), &mut lane, frontier)
            .map_err(anyhow::Error::from_boxed)?;

        // The enclosing probe already checks the full-width verify and its final mark.
        if width < input.len() {
            let tokens = &input[..width];
            let (unit, tables, _) = build_unit(engine, &lane, tokens, true)?;
            let logits = engine.verify_and_head(
                &tables,
                tokens,
                &[unit],
                0..width,
                width,
                None,
                "decode",
                1,
                width,
            )?;
            compare(
                "verify",
                width,
                &bytes(engine, 0, logits)?,
                direct[..width].iter(),
            )?;
            // Discard the speculative suffix. KV rows beyond the committed
            // frontier are invisible and overwritten as the lane advances.
            prefix
                .restore(Some(MarkSlot(0)), &mut lane, frontier)
                .map_err(anyhow::Error::from_boxed)?;
        }
        lanes.push(lane);
        let units = segments(frontier, width);
        let mut tables = Tables::new(
            &units,
            width,
            rank.work.context,
            cache.ring,
            cache.pages,
            cache.slots,
            |i| {
                let lane = &lanes[i];
                ensure!(
                    lane.len == units[i].tokens.start,
                    "decode frontier mismatch"
                );
                Ok(Address {
                    pages: &lane.pages,
                    slot: lane.slot,
                })
            },
        )?;
        tables.decode = true;
        tables.decode_stride(cache.pages, rank.work.context)?;
        let tokens: Vec<_> = input[..width].iter().rev().copied().collect();
        let logits = engine.verify_and_head(
            &tables,
            &tokens,
            &units,
            0..width,
            width,
            None,
            "decode",
            width,
            width,
        )?;
        compare(
            "decode",
            width,
            &bytes(engine, 0, logits)?,
            direct[..width].iter().rev(),
        )?;
        for lane in &mut lanes {
            lane.len += 1;
        }
        checked += width;
    }
    Ok(checked)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_lane_advances_one_position_per_width() {
        let mut positions = Vec::new();
        for width in 1..=128 {
            positions.push(1359);
            let units = segments(1359, width);
            assert_eq!(units.len(), width);
            for (row, unit) in units.iter().enumerate() {
                let pos = &mut positions[row];
                assert_eq!(unit.sequence, row);
                assert_eq!(unit.rows, row..row + 1);
                assert_eq!(unit.tokens, *pos..*pos + 1);
                *pos += 1;
            }
        }
        assert_eq!(positions[0], 1487);
        assert_eq!(positions[127], 1360);
    }
}
