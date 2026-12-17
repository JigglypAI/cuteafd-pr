//! GPTQModel 01bd662a2, docs/exl3-fitq-layout.md §§3.3 and 3.7.
//! A cyclic coarse stream followed by the optional fine words.
use super::{K0, K1};

pub(super) const Q3: i32 = 10325;
pub(super) const SYAV: i32 = 25;

pub(super) fn codes(marker: i32, tile: &[u8]) -> [u8; 256] {
    let (step, window, bytes) = match marker {
        Q3 | SYAV => (10, 32, 80),
        10345 => (10, 32, 144),
        1035 => (8, 32, 160),
        10355 => (6, 24, 176),
        _ => unreachable!(),
    };
    assert_eq!(tile.len(), bytes);
    let (coarse, fine) = tile.split_at(8 * step);
    let ring = 64 * step;
    let mut result = [0; 256];
    for t in 0..64 {
        let mut x = 0u32;
        for k in 0..window {
            let pos = (ring + step * (t + 1) - window + k) % ring;
            let byte = coarse[4 * (pos / 32) + 3 - (pos % 32) / 8];
            x = (x << 1) | u32::from((byte >> (7 - pos % 8)) & 1);
        }
        let phase = t % 4;
        let word = match marker {
            Q3 | 10345 | 1035 | 10355 => {
                let a = x.wrapping_mul(K0[phase]);
                let b = x.wrapping_mul(K1[phase]);
                (a & 0x0f0f0f0f) + ((a >> 4) & 0x0f0f0f0f) + (b & 0x0f0f0f0f)
            }
            SYAV => {
                let k = [0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded];
                let r = x.wrapping_mul(k[phase]);
                (r & 0x87878787).wrapping_mul(0x11).wrapping_add(r)
            }
            _ => panic!("undefined 2.5-bit marker {marker}"),
        };
        for (v, c) in word.to_le_bytes().into_iter().enumerate() {
            let lane = |i: usize| fine[4 * i + v];
            result[4 * t + v] = match marker {
                10345 => c + 4 * ((lane(t / 4) >> (2 * (t % 4))) & 3),
                10355 => 3 * c + 4 * ((lane(t / 2) >> (4 * (t % 2))) & 15),
                1035 => {
                    // Six 3-bit fields use the low six bits of three bytes.
                    // The remaining two fields span the three high pairs.
                    let base = 3 * (t / 8);
                    let f = match t % 8 {
                        6 => (lane(base) >> 6) | ((lane(base + 1) >> 4) & 4),
                        7 => (lane(base + 1) >> 7) | ((lane(base + 2) >> 5) & 6),
                        i => (lane(base + i / 2) >> (3 * (i % 2))) & 7,
                    };
                    4 * c + 7 * f
                }
                _ => c,
            };
        }
    }
    result
}

#[test]
#[ignore = "requires pinned Q3 and SyAv JSON goldens unpacked under FITQ_3P5_SAMPLES"]
fn distinguish_half_width_codes() {
    use super::{decode, exact, halves, samples};
    let payload = samples("q325.trellis");
    let legacy = samples("t25.trellis");
    assert_eq!(payload.len(), 16 * 80);
    assert_eq!(legacy, payload[..80]);
    let legacy_codes = samples("t25.q");
    assert_eq!(codes(SYAV, &legacy).as_slice(), legacy_codes);
    let expected = samples("q325.q");
    assert_eq!(expected.len(), 4096);
    // Only the first tile has both goldens. All-zero tiles decode identically.
    assert_ne!(legacy_codes, &expected[..256]);
    for (tile, q) in payload.chunks_exact(80).zip(expected.chunks_exact(256)) {
        assert_eq!(codes(Q3, tile), q);
    }
    exact(
        &decode(Q3, &payload, 32, &halves(&samples("q325.srow"))),
        "q325.rotated",
    );
}

#[test]
#[ignore = "requires unpacked GPTQModel 01bd662a2 stream goldens"]
fn higher_streams() {
    use super::{decode, exact, halves, samples};
    use cuteafd_loader_io::formats::exl3_storage::{
        Exl3Codebook, bits_per_weight, bits_tag, tile_bytes,
    };
    for (key, name, bytes, rate) in [
        (10345, "q3k4p5", 144, 4.5),
        (1035, "q3k5", 160, 5.0),
        (10355, "q3k5p5", 176, 5.5),
    ] {
        assert_eq!(tile_bytes(key), bytes);
        assert_eq!(bits_tag(key), name);
        assert_eq!(bits_per_weight(key), rate);
        assert_eq!(Exl3Codebook::Fitq.native_name(key), format!("fitq_{name}"));
        let raw = samples(&format!("{name}.trellis"));
        assert_eq!(raw.len(), 16 * bytes);
        let values: Vec<_> = raw
            .chunks_exact(bytes)
            .flat_map(|tile| codes(key as i32, tile))
            .collect();
        assert_eq!(values, samples(&format!("{name}.q")));
        let scales = halves(&samples(&format!("{name}.srow")));
        exact(
            &decode(key as i32, &raw, 32, &scales),
            &format!("{name}.rotated"),
        );
    }
}
