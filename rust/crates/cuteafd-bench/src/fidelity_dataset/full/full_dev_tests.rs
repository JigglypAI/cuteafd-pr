use super::*;
use sha2::Digest;

#[test]
#[ignore = "dev-tier: requires the private 1214 validation archive and original diagnostic dump"]
fn archived_panel_and_f32_row_integrity() {
    let cache = PathBuf::from(std::env::var_os("CUTEAFD_FIDELITY_HF_CACHE").unwrap());
    let source = PathBuf::from(std::env::var_os("CUTEAFD_FIDELITY_VALIDATION_DIR").unwrap());
    let diagnostic = PathBuf::from(std::env::var_os("CUTEAFD_FIDELITY_ARMS_DIR").unwrap());
    let panel = Panel::load(&cache, &source).unwrap();
    let generated =
        panel.windows.iter().map(|w| w.roles[w.score_from..].iter().filter(|r| *r == "gen").count()).sum::<usize>();
    assert_eq!(generated, 22110);
    // The legacy Standard-v2 dump exercises only numerical decoding. It has
    // no producer digest and must never be promoted to a capture.
    let base = diagnostic.join("int8");
    let report: Value = serde_json::from_slice(&std::fs::read(base.join("fidelity.json")).unwrap()).unwrap();
    assert!(serde_json::from_value::<Capture>(report.clone()).is_err());
    let record = &report["decode"]["score"]["records"][0];
    let i = panel.windows.iter().position(|w| record["window"] == w.id).unwrap();
    let w = &panel.windows[i];
    let r = &panel.rows.windows[i];
    let bytes = reference_bytes(&source, r).unwrap();
    let row = std::fs::read(base.join("dump/rows/window-decode-000/row-00000000.safetensors")).unwrap();
    let engine = tensor(&row, "log_probs", "F32", &[VOCAB]).unwrap();
    let reference = &bytes[..VOCAB * 2];
    let pos = w.score_from;
    let observed = score_row(w, pos, reference, engine).unwrap().unwrap();
    assert_eq!(record["position"], observed.position);
    assert_eq!(record["argmax"], observed.argmax);
    assert_eq!(record["reference_argmax"], observed.reference_argmax);
    assert!((record["nll"].as_f64().unwrap() - observed.nll).abs() < 1e-8);
    assert!(observed.kl.is_finite() && observed.kl >= 0.);
    assert!(score_row(w, pos, reference, &engine[1..]).is_err());
    let mut invalid = engine.to_vec();
    invalid[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(score_row(w, pos, reference, &invalid).is_err());
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("full")).unwrap();
    let path = dir.path().join("full").join(&r.path);
    std::fs::write(&path, reference).unwrap();
    assert!(reference_bytes(dir.path(), r).is_err());
}

#[test]
#[ignore = "dev-tier: requires the private 1214 validation archive"]
fn original_teacher_inventory_checks_order_and_labels() {
    let cache = PathBuf::from(std::env::var_os("CUTEAFD_FIDELITY_HF_CACHE").unwrap());
    let source = PathBuf::from(std::env::var_os("CUTEAFD_FIDELITY_VALIDATION_DIR").unwrap());
    let panel = Panel::load(&cache, &source).unwrap();
    // Derive only the teacher inventory from the sealed rows index. This has
    // no candidate hashes, provenance or scores and cannot be read as a capture.
    let mut inventory: Vec<_> = panel
        .windows
        .iter()
        .zip(&panel.rows.windows)
        .map(|(w, r)| {
            let mut teacher = sha2::Sha256::new();
            for id in &w.tokens {
                teacher.update(id.to_le_bytes());
            }
            let rows: Vec<_> = r
                .positions
                .iter()
                .enumerate()
                .map(|(i, &pos)| {
                    json!({
                        "position":pos,"next":w.tokens[pos],"role":w.roles[pos],
                        "file":format!("row-{i:08}.safetensors")
                    })
                })
                .collect();
            json!({"id":r.id,"score_from":r.positions[0],"token_count":w.tokens.len(),
            "teacher_u32le_sha256":format!("{:x}",teacher.finalize()),"rows":rows})
        })
        .collect();
    let check = |saved: &[Value]| verify_windows(saved, &panel.windows);
    check(&inventory).unwrap();
    assert!(check(&inventory[1..]).is_err());
    inventory.swap(0, 1);
    assert!(check(&inventory).is_err());
    inventory.swap(0, 1);
    let saved = inventory[0].clone();
    for (path, bad) in [
        ("/teacher_u32le_sha256", json!("altered")),
        ("/rows/0/next", json!(VOCAB)),
        ("/rows/0/role", json!("forged")),
        ("/rows/0/position", json!(0)),
    ] {
        *inventory[0].pointer_mut(path).unwrap() = bad;
        assert!(check(&inventory).is_err(), "{path}");
        inventory[0] = saved.clone();
    }
    inventory[0]["rows"].as_array_mut().unwrap().swap(0, 1);
    assert!(check(&inventory).is_err());
    inventory[0] = saved;
    inventory[0]["rows"].as_array_mut().unwrap().pop();
    assert!(check(&inventory).is_err());
}
