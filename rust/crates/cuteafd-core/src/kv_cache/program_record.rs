//! The KV record a compiled MLA program reads or writes, as its exporter recorded it.
//!
//! A program's name says which record it is for, but only its geometry says which one was
//! compiled. Every 512 + 64 record has its own size, so any one of the fields below is enough
//! to tell two records apart.

use super::MlaKvLayout;
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MlaProgramRecordError {
    #[error("program {0} does not say which KV record it was compiled for (kv_cache, record_bytes or row_bytes)")]
    Unrecorded(String),
    #[error("program {program} was compiled for {field} {found}; {layout} MLA records need {expected}")]
    Mismatch { program: String, field: &'static str, found: String, layout: &'static str, expected: String },
}

impl MlaKvLayout {
    /// Refuses `program` unless every KV field its `geometry` records is this layout's 512 + 64
    /// record: readers and writers name the kernel's `kv_cache` (writers also `record_bytes`),
    /// raw page gathers the `row_bytes` they copy. A program that records none is refused.
    pub fn require_program_record(self, program: &str, geometry: &Value) -> Result<(), MlaProgramRecordError> {
        let expected = [("kv_cache", Value::from(self.kernel_kv_cache(true))),
            ("record_bytes", Value::from(self.record_bytes())), ("row_bytes", Value::from(self.record_bytes()))];
        let mut recorded = false;
        for (field, expected) in expected {
            let Some(found) = geometry.get(field) else { continue };
            recorded = true;
            if *found != expected {
                return Err(MlaProgramRecordError::Mismatch { program: program.into(), field, found: found.to_string(),
                    layout: self.label(), expected: expected.to_string() });
            }
        }
        if recorded { Ok(()) } else { Err(MlaProgramRecordError::Unrecorded(program.into())) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhysicalKvLayout;
    use serde_json::json;

    #[test]
    fn a_program_is_accepted_only_for_the_record_it_was_compiled_for() {
        // The `kv_cache` spellings and record sizes sparkinfer's exporters write.
        let compiled = [(MlaKvLayout::Bf16, "bf16", 1152), (MlaKvLayout::Fp8, "fp8", 656), (MlaKvLayout::I8, "i8:bf16", 672),
            (MlaKvLayout::I8RopeI8, "i8:i8", 608), (MlaKvLayout::I4, "i4:bf16", 416), (MlaKvLayout::I4RopeI8, "i4:i8", 352)];
        assert_eq!(compiled.map(|(layout, ..)| layout).as_slice(), MlaKvLayout::ALL);
        for &launch in MlaKvLayout::ALL {
            for (record, kv_cache, bytes) in compiled {
                for geometry in [json!({"kv_cache": kv_cache}), json!({"kv_cache": kv_cache, "record_bytes": bytes}),
                    json!({"row_bytes": bytes, "page_bytes": bytes * 64})] {
                    let checked = launch.require_program_record("hy4_test", &geometry);
                    assert_eq!(checked.is_ok(), launch == record, "{launch:?} with {geometry}: {checked:?}");
                }
            }
        }
    }

    #[test]
    fn every_recorded_field_must_agree_and_one_is_enough() {
        // A raw gather records only its row size, so no two records may share one.
        let sizes = MlaKvLayout::ALL.iter().map(|layout| layout.record_bytes()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(sizes.len(), MlaKvLayout::ALL.len(), "two records share a size: {sizes:?}");
        let names = MlaKvLayout::ALL.iter().map(|layout| layout.kernel_kv_cache(true)).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(names.len(), MlaKvLayout::ALL.len(), "two records share a kernel name: {names:?}");
        for &layout in MlaKvLayout::ALL {
            let bytes = layout.record_bytes();
            let full = json!({"kv_cache": layout.kernel_kv_cache(true), "record_bytes": bytes, "row_bytes": bytes});
            layout.require_program_record("p", &full).unwrap();
            for field in ["kv_cache", "record_bytes", "row_bytes"] {
                let mut without = full.clone();
                without.as_object_mut().unwrap().remove(field);
                layout.require_program_record("p", &without).unwrap_or_else(|error| panic!("{layout:?} without {field}: {error}"));
                let only = json!({field: full[field]});
                layout.require_program_record("p", &only).unwrap_or_else(|error| panic!("{layout:?} only {field}: {error}"));
                // The other two fields still agree; this one names another record.
                for &other in MlaKvLayout::ALL.iter().filter(|other| **other != layout) {
                    let mut mixed = full.clone();
                    mixed[field] = if field == "kv_cache" { other.kernel_kv_cache(true).into() } else { other.record_bytes().into() };
                    assert!(matches!(layout.require_program_record("p", &mixed),
                        Err(MlaProgramRecordError::Mismatch { field: found, .. }) if found == field), "{layout:?} {field} as {other:?}");
                }
            }
        }
    }

    #[test]
    fn a_program_with_mixed_or_missing_record_fields_is_refused() {
        let layout = MlaKvLayout::I8;
        // Each field is checked, not only the first one present.
        for geometry in [json!({"kv_cache": "i8:bf16", "record_bytes": 656}), json!({"kv_cache": "fp8", "record_bytes": 672}),
            json!({"kv_cache": "i8:bf16", "row_bytes": 608}), json!({"kv_cache": null}), json!({"row_bytes": "672"})] {
            assert!(matches!(layout.require_program_record("p", &geometry), Err(MlaProgramRecordError::Mismatch { .. })), "{geometry}");
        }
        for geometry in [Value::Null, json!({}), json!({"heads": 64, "page_bytes": 43008})] {
            assert_eq!(layout.require_program_record("p", &geometry), Err(MlaProgramRecordError::Unrecorded("p".into())));
        }
    }
}
