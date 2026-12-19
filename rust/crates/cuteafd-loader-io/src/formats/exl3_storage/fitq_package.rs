//! Offline routed FITQ storage checks. A header can give a tile size, but cannot
//! prove which code was actually written. Read the four marker bytes separately.
use super::*;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeSet;

/// A bare 40-int16 extent has no code identity. A physical marker can stand
/// alone, or a header estimate can name its code. Require both when supplied.
pub fn identify_2p5(marker: Option<u32>, code: Option<&str>) -> Result<usize> {
    ensure!(
        marker.is_some() || code.is_some(),
        "2.5-bit FITQ code is unspecified"
    );
    let fitq = Exl3Codebook::Fitq;
    ensure!(
        marker.is_none_or(|m| m == fitq.marker_value(FITQ_Q3K2P5))
            && code.is_none_or(|c| c == fitq.native_name(FITQ_Q3K2P5)),
        "unknown or conflicting 2.5-bit FITQ identity"
    );
    Ok(FITQ_Q3K2P5)
}

/// Cross-check the routed subset of a format-2 or format-3 tensor_storage map against the
/// same subset of safetensors headers. The result retains the actual code ids.
pub fn checked_map(
    headers: &[SafetensorsTensorMetadata],
    metadata: &Value,
) -> Result<Exl3StorageMap> {
    use crate::formats::exl3_contract::routed;
    ensure!(
        metadata["codebook"] == "fitq" && stated_fitq_format(&metadata[FITQ_FORMAT_KEY]),
        "expected a FITQ format 2 or 3 package"
    );
    let mut names = BTreeSet::new();
    for header in headers {
        ensure!(
            names.insert(&header.name),
            "duplicate tensor {}",
            header.name
        );
        let (stem, suffix) = header
            .name
            .rsplit_once('.')
            .context("missing FITQ tensor suffix")?;
        ensure!(
            routed(stem) && EXL3_SUFFIXES.contains(&suffix),
            "unexpected routed tensor {}",
            header.name
        );
    }
    let derived = derive_storage_map(headers)?;
    let storage = &metadata["tensor_storage"];
    let declared = parse_storage_map("tensor_storage", storage)?;
    ensure!(
        !declared.is_empty()
            && storage
                .as_object()
                .is_some_and(|entries| entries.len() == declared.len()),
        "expected a routed FITQ module for every storage entry"
    );
    verify_storage_map("tensor_storage", &declared, &derived)?;
    check_fitq_format(metadata, &declared).map_err(anyhow::Error::msg)?;
    for (name, module) in &declared {
        ensure!(
            module.codebook.is_fitq(),
            "{name}: expected FITQ"
        );
    }
    Ok(declared)
}

/// Verify the marker and the companion payloads. Trellis bytes have
/// no forbidden bit patterns and are never materialized during this pass.
pub fn check_payloads(
    headers: &[SafetensorsTensorMetadata],
    map: &Exl3StorageMap,
    mut read: impl FnMut(&SafetensorsTensorMetadata) -> Result<Vec<u8>>,
) -> Result<()> {
    for header in headers {
        let (name, suffix) = header
            .name
            .rsplit_once('.')
            .context("missing FITQ tensor suffix")?;
        if suffix == "trellis" {
            continue;
        }
        let module = map.get(name).context("unknown FITQ projection")?;
        let bytes = read(header)?;
        ensure!(
            bytes.len() as u64 == header.byte_length,
            "{}: short or excess payload",
            header.name
        );
        if suffix == "fitq" {
            let actual = u32::from_le_bytes(
                bytes
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("invalid FITQ marker length"))?,
            );
            ensure!(
                actual == module.codebook.marker_value(module.bits),
                "{name}: marker {actual} disagrees with {} ({})",
                module.codebook.native_name(module.bits),
                module.bits
            );
            continue;
        }
        if suffix == "fitq_srow" {
            crate::formats::dense_trellis::validate_fitq_row_scale(name, &bytes, module.codebook)?;
            continue;
        }
        if suffix == "suh" {
            crate::formats::dense_trellis::validate_fitq_input_signs(name, &bytes)?;
            continue;
        }
        for (i, pair) in bytes.chunks_exact(2).enumerate() {
            let word = u16::from_le_bytes([pair[0], pair[1]]);
            let magnitude = word & 0x7fff;
            let valid = match suffix {
                "svh" => matches!(magnitude, 0 | 0x3c00),
                _ => false,
            };
            ensure!(valid, "{}: invalid binary16 value at {i}", header.name);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q3_half_keeps_identity_even_when_the_other_tier_is_empty() {
        let key = FITQ_Q3K2P5;
        assert!(identify_2p5(Some(25), None).is_err());
        {
            let id = key;
            let name = Exl3Codebook::Fitq.native_name(id);
            assert_eq!(identify_2p5(Some(id as u32), None).unwrap(), id);
            assert_eq!(identify_2p5(None, Some(name)).unwrap(), id);
            assert_eq!(identify_2p5(Some(id as u32), Some(name)).unwrap(), id);
        }
        assert!(identify_2p5(None, None).is_err());
        assert!(identify_2p5(Some(80), None).is_err());
        assert!(identify_2p5(Some(25), Some("fitq_q3k2p5")).is_err());
        assert!(identify_2p5(Some(10325), Some("fitq_t2p5")).is_err());
        assert_eq!(Exl3Codebook::Fitq.marker_value(key), 10325);
        assert_eq!(Exl3Codebook::Fitq.native_name(key), "fitq_q3k2p5");
        assert_eq!(fitq_declared_key("fitq_q3k2p5"), Some(key));
        assert_eq!(bits_tag(key), "q3k2p5");
        assert_eq!(trellis_width(key), 40);
        assert_eq!(tile_bytes(key), 80);
        assert_eq!(bits_per_weight(key), 2.5);
        assert_eq!(fitq_srow_header_bytes(key), 16);
        assert!(declares_bits(&Value::from(2.5), key));
        for bad in [
            Value::from(25),
            Value::from(10325),
            Value::from(2),
            Value::from("2.5"),
        ] {
            assert!(!declares_bits(&bad, key));
        }
    }

    #[test]
    fn split_half_width_keeps_code_id_and_exact_rate() {
        let key = FITQ_Q2K3P5;
        assert_eq!(Exl3Codebook::Fitq.marker_value(key), 10235);
        assert_eq!(Exl3Codebook::Fitq.native_name(key), "fitq_q2k3p5");
        assert_eq!(bits_tag(key), "q2k3p5");
        assert_eq!(trellis_width(key), 56);
        assert_eq!(tile_bytes(key), 112);
        assert_eq!(bits_per_weight(key), 3.5);
        assert_eq!(fitq_srow_header_bytes(key), 16);
        for bad in [
            Value::from("3.5"),
            Value::from(3),
            Value::from(4),
            Value::from(10235),
        ] {
            assert!(!declares_bits(&bad, key));
        }
    }
}
