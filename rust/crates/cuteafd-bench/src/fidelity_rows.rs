//! Bounded-memory full-vocabulary scoring against sealed f16 reference rows.
mod capture;
pub(crate) use capture::Capture;
use crate::reference::{Fidelity, Window};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Deserialize)]
pub struct RowsManifest {
    pub schema: String,
    pub set_sha256: String,
    pub checkpoint: String,
    pub vocab: usize,
    pub dtype: String,
    pub kind: String,
    pub windows: Vec<RowsWindow>,
}
#[derive(Debug, Deserialize)]
pub struct RowsWindow {
    pub id: String,
    pub path: PathBuf,
    pub sha256: String,
    pub positions: Vec<usize>,
    pub shape: Vec<usize>,
}
#[derive(Deserialize)]
struct DumpRow {
    position: usize,
    vocab_size: usize,
    file: PathBuf,
    tensor: String,
    dtype: String,
    byte_order: String,
    bytes: Option<u64>,
    sha256: Option<String>,
}

fn beneath(root: &Path, path: &Path) -> Result<PathBuf> {
    ensure!(path.components().all(|c| matches!(c, Component::Normal(_))), "unsafe row path {}", path.display());
    Ok(root.join(path))
}

pub fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut bytes = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut bytes)?;
        if n == 0 { break; }
        hasher.update(&bytes[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn manifest(root: &Path, checkpoint: &str, set_sha256: &str, vocab: usize) -> Result<RowsManifest> {
    let rows: RowsManifest = cuteafd_loader_io::read_json_file(&root.join("rows.json"))?;
    ensure!(rows.schema == "cuteafd.fidelity.rows/1" && rows.kind == "log_softmax" && rows.dtype == "<f2",
        "unsupported full-row manifest");
    ensure!(rows.checkpoint == checkpoint && rows.set_sha256 == set_sha256 && rows.vocab == vocab,
        "full-row checkpoint, set or vocabulary mismatch");
    Ok(rows)
}

pub fn coverage(rows: &RowsManifest, windows: &[Window]) -> Result<()> {
    let by_id: BTreeMap<_, _> = rows.windows.iter().map(|w| (w.id.as_str(), w)).collect();
    ensure!(by_id.len() == rows.windows.len() && by_id.len() == windows.len(),
        "full-row manifest window coverage differs from panel");
    let expected: std::collections::BTreeSet<_> = windows.iter().map(|w| w.id.as_str()).collect();
    ensure!(expected.len() == windows.len(), "duplicate panel window");
    for window in windows {
        let row = by_id.get(window.id.as_str()).context("full-row panel window missing")?;
        ensure!(row.positions == window.positions.iter().map(|p| p.pos).collect::<Vec<_>>()
            && row.shape == [row.positions.len(), rows.vocab],
            "full-row manifest positions or shape differ for {}", window.id);
    }
    Ok(())
}

fn half_raw(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 10) & 31;
    let mantissa = bits & 1023;
    match exp {
        0 => sign * f64::from(mantissa) * 2.0f64.powi(-24),
        31 => if mantissa == 0 { sign * f64::INFINITY } else { f64::NAN },
        _ => sign * (1.0 + f64::from(mantissa) / 1024.0) * 2.0f64.powi(i32::from(exp) - 15),
    }
}

pub(crate) fn half_table() -> &'static [f64; 65536] {
    static TABLE: std::sync::OnceLock<Box<[f64; 65536]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![0.0f64; 65536].into_boxed_slice();
        for bits in 0..=u16::MAX {
            table[bits as usize] = half_raw(bits);
        }
        table.try_into().expect("fixed 65536-entry half lookup table")
    })
}

pub(crate) fn half(bits: u16) -> f64 {
    half_table()[bits as usize]
}

fn safetensors(path: &Path, tensor: &str, vocab: usize, seal: Option<&mut Sha256>) -> Result<Vec<f64>> {
    let mut file = File::open(path)?;
    let mut prefix = [0u8; 8]; file.read_exact(&mut prefix)?;
    let size = u64::from_le_bytes(prefix);
    ensure!(size <= 1 << 20, "oversized row header");
    let mut header = vec![0u8; size as usize]; file.read_exact(&mut header)?;
    let parsed: serde_json::Value = serde_json::from_slice(&header)?;
    let t = &parsed[tensor];
    ensure!(t["dtype"] == "F32" && t["shape"] == serde_json::json!([vocab]), "row tensor shape/dtype mismatch");
    let start = t["data_offsets"][0].as_u64().context("row offset")?;
    let end = t["data_offsets"][1].as_u64().context("row end")?;
    ensure!(end.checked_sub(start) == Some(vocab as u64 * 4), "row tensor length mismatch");
    file.seek(SeekFrom::Start(8 + size + start))?;
    let mut bytes = vec![0u8; vocab * 4]; file.read_exact(&mut bytes)?;
    if let Some(hash) = seal {
        ensure!(start == 0 && file.metadata()?.len() == 8 + size + end && !path.is_symlink()
            && parsed.as_object().is_some_and(|o| o.len() == 1), "unexpected captured row layout");
        hash.update(prefix);
        hash.update(header);
        hash.update(&bytes);
    }
    Ok(bytes.chunks_exact(4).map(|v| f64::from(f32::from_le_bytes(v.try_into().unwrap()))).collect())
}

/// Normalize rounded log-probabilities before KL; f16 rounding otherwise changes total mass.
pub(crate) fn normalize(log_probs: &mut [f64]) -> Result<()> {
    let mut max = f64::NEG_INFINITY;
    for &x in log_probs.iter() {
        ensure!(x.is_finite() || x == f64::NEG_INFINITY, "invalid log probability");
        if x > max { max = x; }
    }
    ensure!(max.is_finite(), "empty probability distribution");
    let mut sum = 0.0f64;
    for &x in log_probs.iter() {
        sum += (x - max).exp();
    }
    let lse = max + sum.ln();
    for lp in log_probs { *lp -= lse; }
    Ok(())
}

pub fn score(root: &Path, rows: &RowsManifest, window: &Window, dump: &Path, score: &mut Fidelity) -> Result<()> {
    let matches: Vec<_> = rows.windows.iter().filter(|w| w.id == window.id).collect();
    ensure!(matches.len() == 1, "missing or duplicate full-row window {}", window.id);
    let w = matches[0];
    ensure!(w.shape == [w.positions.len(), rows.vocab], "reference row shape mismatch");
    let p_map: BTreeMap<_, _> = w.positions.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    ensure!(p_map.len() == w.positions.len(), "duplicate full reference position");
    ensure!(w.positions == window.positions.iter().map(|p| p.pos).collect::<Vec<_>>(),
        "full reference position coverage differs from panel");
    let ref_path = beneath(root, &w.path)?;
    ensure!(sha256(&ref_path)? == w.sha256, "full reference checksum mismatch");
    let mut reference = File::open(ref_path)?;
    ensure!(reference.metadata()?.len() == (w.positions.len() * rows.vocab * 2) as u64, "reference rows truncated");
    let mut dumps = BTreeMap::new();
    for line in BufReader::new(File::open(dump.join("manifest.jsonl"))?).lines() {
        let row: DumpRow = serde_json::from_str(&line?)?;
        ensure!(row.vocab_size == rows.vocab && row.dtype == "F32" && row.byte_order == "little", "engine row format mismatch");
        ensure!(dumps.insert(row.position, row).is_none(), "duplicate dump position");
    }
    ensure!(dumps.keys().copied().collect::<Vec<_>>() == window.positions.iter().map(|p| p.pos).collect::<Vec<_>>(),
        "engine full-row position coverage differs from panel");
    ensure!(score.missing == 0 && score.non_finite == 0 && score.records.len() == window.positions.len(), "incomplete compact score");
    let mut bytes = vec![0u8; rows.vocab * 2];
    for p in &mut score.records {
        let i = p_map.get(&p.position).context("full reference position missing")?;
        let row = dumps.get(&p.position).context("engine full row missing")?;
        reference.seek(SeekFrom::Start((i * rows.vocab * 2) as u64))?;
        reference.read_exact(&mut bytes)?;
        let mut reference: Vec<_> = bytes.chunks_exact(2).map(|b| half(u16::from_le_bytes(b.try_into().unwrap()))).collect();
        let mut engine = safetensors(&beneath(dump, &row.file)?, &row.tensor, rows.vocab, None)?;
        normalize(&mut reference)?; normalize(&mut engine)?;
        let kl = reference.iter().zip(&engine).filter(|(p, _)| p.is_finite())
            .map(|(p, q)| p.exp() * (p - q)).sum::<f64>();
        ensure!(kl.is_finite() && kl >= -1e-10, "invalid full-vocabulary KL");
        // The compact row and dump must represent the same engine pass.
        let argmax = engine.iter().enumerate().max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .context("empty engine row")?.0 as u32;
        ensure!(argmax == p.argmax, "dump argmax differs from in-band row");
        p.kl = kl.max(0.0);
    }
    *score = Fidelity::from_records(std::mem::take(&mut score.records));
    Ok(())
}

/// Compute the engine tail directly from its full row, avoiding rounded top-mass cancellation.
pub fn score_compact(vocab: usize, window: &Window, dump: &Path, score: &mut Fidelity) -> Result<()> {
    score_compact_with_capture(vocab, window, dump, score, None)
}

pub(crate) fn score_compact_with_capture(vocab: usize, window: &Window, dump: &Path,
    score: &mut Fidelity, capture: Option<&mut Capture>) -> Result<()> {
    let mut dumps = BTreeMap::new();
    let mut inventory = Vec::new();
    let index = std::fs::read(dump.join("manifest.jsonl"))?;
    for line in index.as_slice().lines() {
        let row: DumpRow = serde_json::from_str(&line?)?;
        ensure!(row.vocab_size == vocab && row.dtype == "F32" && row.byte_order == "little", "engine row format mismatch");
        ensure!(dumps.insert(row.position, row).is_none(), "duplicate dump position");
    }
    ensure!(dumps.keys().copied().collect::<Vec<_>>() == window.positions.iter().map(|p| p.pos).collect::<Vec<_>>()
        && score.missing == 0 && score.non_finite == 0 && score.records.len() == window.positions.len(),
        "incomplete compact dataset score");
    for (record, reference) in score.records.iter_mut().zip(&window.positions) {
        ensure!(record.position == reference.pos, "compact record order differs");
        let row = &dumps[&record.position];
        let path = beneath(dump, &row.file)?;
        let mut hash = capture.as_ref().map(|_| Sha256::new());
        let mut engine = safetensors(&path, &row.tensor, vocab, hash.as_mut())?;
        if let Some(hash) = hash {
            ensure!(row.file == PathBuf::from(format!("row-{:08}.safetensors", inventory.len()))
                && row.tensor == "log_probs" && engine.iter().all(|x| x.is_finite()),
                "invalid capture row");
            let digest = format!("{:x}", hash.finalize());
            ensure!(row.sha256.as_ref() == Some(&digest) && row.bytes == Some(path.metadata()?.len()),
                "missing or mismatched producer digest at position {}", record.position);
            inventory.push(serde_json::json!({"position":record.position, "role":record.role,
                "next":reference.next, "file":row.file, "bytes":row.bytes, "sha256":digest}));
        }
        normalize(&mut engine)?;
        let argmax = engine.iter().enumerate().max_by(|(ia,a),(ib,b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .context("empty engine row")?.0 as u32;
        ensure!(argmax == record.argmax, "dump argmax differs from in-band row");
        record.kl = compact_kl(reference, &engine)?;
        record.nll = -engine[reference.next as usize];
    }
    if let Some(capture) = capture {
        capture.windows.push(capture::inventory(window, &index, inventory)?);
    }
    *score = Fidelity::from_records(std::mem::take(&mut score.records));
    Ok(())
}

/// Top-K plus tail on a validated compact reference and normalized engine row.
pub(crate) fn compact_kl(reference: &crate::reference::CompactPosition, engine: &[f64]) -> Result<f64> {
    let mut chosen = vec![false; engine.len()];
    let mut kl = 0.0;
    for t in &reference.top {
        chosen[t.id as usize] = true;
        kl += t.lp.exp() * (t.lp - engine[t.id as usize]);
    }
    let peak = engine.iter().zip(&chosen).filter(|(_, selected)| !**selected)
        .map(|(lp,_)| *lp).fold(f64::NEG_INFINITY, f64::max);
    let tail = peak + engine.iter().zip(&chosen).filter(|(_,selected)| !**selected)
        .map(|(lp,_)| (lp - peak).exp()).sum::<f64>().ln();
    if reference.tail_lp.is_finite() { kl += reference.tail_lp.exp() * (reference.tail_lp - tail); }
    ensure!(kl.is_finite() && kl >= -1e-10, "invalid compact KL");
    Ok(kl.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f16_decoding_and_normalization() {
        assert_eq!(half(0x3c00), 1.0); assert_eq!(half(0xc000), -2.0);
        assert_eq!(half(1), 2.0f64.powi(-24)); assert_eq!(half(0xfc00), f64::NEG_INFINITY);
        let mut p = [-0.7, -0.7]; normalize(&mut p).unwrap();
        assert!((p[0] + 2.0f64.ln()).abs() < 1e-12);
        assert!(normalize(&mut [f64::NAN]).is_err());
    }
    #[test]
    fn full_rows_match_probe_and_reject_corrupt_reference() {
        use crate::reference::{CompactPosition, Top};
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path();
        let path = root.join("reference.bin");
        // Rounded f16 log probabilities normalize to an exactly uniform distribution.
        std::fs::write(&path, [0xb98bu16.to_le_bytes(), 0xb98bu16.to_le_bytes()].concat()).unwrap();
        let mut rows = RowsManifest { schema: "cuteafd.fidelity.rows/1".into(), set_sha256: "set".into(),
            checkpoint: "checkpoint".into(), vocab: 2, dtype: "<f2".into(), kind: "log_softmax".into(),
            windows: vec![RowsWindow { id: "A1".into(), path: "reference.bin".into(), sha256: sha256(&path).unwrap(),
                positions: vec![1], shape: vec![1, 2] }] };
        let window = Window { id: "A1".into(), block: "A".into(), bucket: "0-2K".into(), tokens: vec![0, 0],
            roles: vec!["ctx".into(), "gen".into()], score_from: 1, top_k: 2, media: Vec::new(),
            positions: vec![CompactPosition { pos: 1, next: 0, next_lp: -2.0f64.ln(),
                top: vec![Top { id: 0, lp: -2.0f64.ln() }, Top { id: 1, lp: -2.0f64.ln() }],
                tail_lp: f64::NEG_INFINITY }] };
        coverage(&rows, &[window.clone()]).unwrap();
        assert!(coverage(&rows, &[]).is_err());
        let mut other = window.clone(); other.id = "other".into();
        assert!(coverage(&rows, &[other]).is_err());
        assert!(coverage(&rows, &[window.clone(), window.clone()]).is_err());
        rows.windows[0].positions[0] = 2;
        assert!(coverage(&rows, &[window.clone()]).is_err());
        rows.windows[0].positions[0] = 1;
        rows.windows[0].shape = vec![2, 2];
        assert!(coverage(&rows, &[window.clone()]).is_err());
        rows.windows[0].shape = vec![1, 2];
        rows.windows.push(RowsWindow { id: "A1".into(), path: "reference.bin".into(),
            sha256: String::new(), positions: vec![1], shape: vec![1, 2] });
        assert!(coverage(&rows, &[window.clone()]).is_err());
        rows.windows.pop();
        let dump = root.join("dump");
        let probe = Probe::new(ProbeSpec { dump_rows: Some(dump.clone()), want: window.want(), top_k: 2,
            ..ProbeSpec::default() });
        probe.row(1, &[0.0, 0.0]);
        let mut f = window.score(&probe.record().rows);
        score(root, &rows, &window, &dump, &mut f).unwrap();
        assert_eq!(f.kl, 0.0); assert_eq!(f.top1, 1.0);
        // A one-id support plus actual engine tail matches the full uniform row.
        let mut compact = window.clone();
        compact.positions[0].top.truncate(1);
        compact.positions[0].tail_lp = -2.0f64.ln();
        let mut compact_score = compact.score(&probe.record().rows);
        score_compact(2, &compact, &dump, &mut compact_score).unwrap();
        assert_eq!(compact_score.kl, 0.0);
        assert!((compact_score.nll - 2.0f64.ln()).abs() < 1e-12);
        // A legacy write cannot be upgraded to a capture after the fact.
        let mut capture = Capture { job: 12, command: vec!["bench".into()], windows: vec![] };
        assert!(score_compact_with_capture(2, &compact, &dump, &mut compact_score, Some(&mut capture))
            .unwrap_err().to_string().contains("producer digest"));
        let dump = root.join("capture");
        let live = Probe::new(ProbeSpec { dump_rows: Some(dump.clone()), dump_hashes: true,
            want: compact.want(), top_k: 2, ..ProbeSpec::default() });
        live.row(1, &[0.0, 0.0]);
        let mut compact_score = compact.score(&live.record().rows);
        score_compact_with_capture(2, &compact, &dump, &mut compact_score, Some(&mut capture)).unwrap();
        let row_path = dump.join("row-00000000.safetensors");
        let saved = &capture.windows[0];
        assert_eq!(saved["index_sha256"], sha256(&dump.join("manifest.jsonl")).unwrap());
        assert_eq!(saved["teacher_u32le_sha256"], format!("{:x}", Sha256::digest([0; 8])));
        assert_eq!(saved["rows"][0]["sha256"], sha256(&row_path).unwrap());
        assert_eq!(saved["rows"][0]["bytes"], row_path.metadata().unwrap().len());
        assert_eq!(saved["rows"][0]["role"], "gen");
        let report = crate::sample::full_report();
        let panel = report.panel("fidelity").unwrap().latest().unwrap();
        let mut run: crate::fidelity::Run = serde_json::from_value(panel["decode"].clone()).unwrap();
        run.tier = "full".into();
        run.checkpoint = crate::report::hub_repo(report.server.configuration.snapshot.as_deref().unwrap()).unwrap();
        let snapshot = format!("/hf/models--{}/snapshots/{}", run.checkpoint.replace('/', "--"), "a".repeat(40));
        run.settings = serde_json::json!({"model":run.checkpoint, "snapshot":snapshot,
            "settings":report.server.configuration.settings});
        let finish = |run: &crate::fidelity::Run, count| Capture {
            job: capture.job, command: capture.command.clone(), windows: capture.windows.clone()
        }.finish(&dump, run, 2, count);
        assert!(finish(&run, 2).is_err());
        let mut invalid = run.clone();
        invalid.settings["settings"][0]["source"] = "unresolved".into();
        assert!(finish(&invalid, 1).is_err());
        invalid.settings["snapshot"] = "missing".into();
        assert!(finish(&invalid, 1).is_err());
        assert!(!dump.join("capture.json").exists());
        finish(&run, 1).unwrap();
        assert!(finish(&run, 1).is_err());
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(dump.join("capture.json")).unwrap()).unwrap();
        assert_eq!(manifest["server"], run.settings);
        assert_eq!(manifest["snapshot_revision"], "a".repeat(40));
        assert_eq!(manifest["windows"][0], *saved);
        let mut bytes = std::fs::read(&row_path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(&row_path, &bytes).unwrap();
        assert_ne!(saved["rows"][0]["sha256"], sha256(&row_path).unwrap());
        assert!(score_compact_with_capture(2, &compact, &dump, &mut compact_score, Some(&mut capture))
            .unwrap_err().to_string().contains("producer digest"));
        bytes.pop();
        std::fs::write(&row_path, &bytes).unwrap();
        assert!(score_compact_with_capture(2, &compact, &dump, &mut compact_score, Some(&mut capture)).is_err());
        std::fs::remove_file(&row_path).unwrap();
        assert!(score_compact_with_capture(2, &compact, &dump, &mut compact_score, Some(&mut capture)).is_err());
        assert_eq!(capture.windows.len(), 1);
        let extra_dump = root.join("extra-dump");
        let extra = Probe::new(ProbeSpec { dump_rows: Some(extra_dump.clone()), want: window.want(), top_k: 2,
            ..ProbeSpec::default() });
        extra.row(1, &[0.0, 0.0]); extra.row(2, &[0.0, 0.0]);
        let mut extra_score = window.score(&extra.record().rows);
        assert!(score(root, &rows, &window, &extra_dump, &mut extra_score).unwrap_err().to_string().contains("coverage"));
        std::fs::write(&path, [0u8; 4]).unwrap();
        assert!(score(root, &rows, &window, &dump, &mut f).unwrap_err().to_string().contains("checksum"));
    }
    #[test]
    fn paths_do_not_escape_row_root() {
        assert!(beneath(Path::new("/rows"), Path::new("../bad")).is_err());
        assert!(beneath(Path::new("/rows"), Path::new("/bad")).is_err());
        assert_eq!(beneath(Path::new("/rows"), Path::new("A/log_probs.bin")).unwrap(), Path::new("/rows/A/log_probs.bin"));
    }
}
