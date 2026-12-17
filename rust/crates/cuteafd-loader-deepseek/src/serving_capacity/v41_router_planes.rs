//! Where the six planes of V4.1's router storage sit in their one allocation. The engine places them and the planner
//! charges them from here.

/// Bytes a row takes in each plane: hidden, mask, scores, ids, routing, wire.
pub const ROW_BYTES: [usize; 6] = [10240, 1, 1536, 24, 24, 5280];

/// Where a separate allocation would start at least. The routed experts refuse an input plane that isn't 16-byte aligned, and
/// 24-byte rows leave the plane behind them off by 8 at an odd row count.
pub const ALIGN: usize = 256;

/// Hidden and wire come first, so that their host pages end inside the allocation.
const ORDER: [usize; 6] = [0, 5, 2, 3, 4, 1];

/// The offset of each plane at `rows` rows, in [`ROW_BYTES`] order, and the bytes of all.
pub fn layout(rows: usize) -> ([usize; 6], usize) {
    let (mut offsets, mut end) = ([0usize; 6], 0usize);
    for plane in ORDER {
        offsets[plane] = end.next_multiple_of(ALIGN);
        end = offsets[plane] + ROW_BYTES[plane] * rows;
    }
    (offsets, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_plane_is_aligned_and_whole_at_any_row_count() {
        for rows in (1..=257).chain([2048, 2752, 8256]) {
            let (offsets, bytes) = layout(rows);
            let mut planes: Vec<_> = (0..6).map(|plane| offsets[plane]..offsets[plane] + ROW_BYTES[plane] * rows).collect();
            planes.sort_by_key(|plane| plane.start);
            assert!(planes.iter().all(|plane| plane.start % ALIGN == 0), "{rows} rows: {planes:?}");
            assert!(planes.windows(2).all(|pair| pair[0].end <= pair[1].start) && planes[5].end == bytes, "{rows} rows: {planes:?}");
            // Nothing is lost at the row counts of the standard shapes.
            if rows % 64 == 0 { assert_eq!(bytes, rows * ROW_BYTES.iter().sum::<usize>()); }
        }
    }
}
