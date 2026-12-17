//! Join the offline MC plan to the actual decode inputs. Use raw JSON here
//! so the oracle does not duplicate the loader's selection or offset parser.
use super::{Tensor, check_flat, check_q325, projection, reference};
use anyhow::{Context, Result, ensure};
use cuteafd_loader_placement::formats::fitq_package::{Layer, visit_view};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

const BACKBONE: &str = "experts-00001-of-00001.safetensors";
const DRAFT: &str = "k8-compact-00001-of-00001.safetensors";
const FLAT: usize = 10235;

struct Shard {
    file: File,
    base: u64,
    header: Value,
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let size = u64::from_le_bytes(prefix);
        ensure!(size <= file.metadata()?.len() - 8);
        let header = serde_json::from_reader((&mut file).take(size))?;
        Ok(Self {
            file,
            base: 8 + size,
            header,
        })
    }

    fn check(
        &self,
        index: &Value,
        shard: &str,
        h: &Tensor,
        id: usize,
        expected: usize,
    ) -> Result<()> {
        let name = h.name.as_str();
        ensure!(index[name] == shard, "{name}: shard");
        let offsets = &self.header[name]["data_offsets"];
        let start = offsets[0].as_u64().context("missing start")?;
        let end = offsets[1].as_u64().context("missing end")?;
        ensure!(
            self.base + start == h.byte_offset && end.checked_sub(start) == Some(h.byte_length),
            "{name}: extent"
        );
        ensure!(id == expected, "{name}: code");
        Ok(())
    }
}

#[test]
#[ignore = "requires verified FITQ_3P5_SAMPLES flat MC package"]
fn decode_planned_views() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("FITQ_3P5_SAMPLES").unwrap()).join("pkg-flat-3p5");
    check_views(&root, false, FLAT)
}

#[test]
#[ignore = "published K3P5 Qwen4 MC snapshot"]
fn published_views() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("HF_HOME").unwrap())
        .join("hub/models--wrldsuksgo2mars--Qwen4-35B-A3B-FITQp-K3P5-MC/snapshots/f3ab23f16b3c336c9de4d44f30f1c3ba5c35d4d1");
    check_views(&root, true, FLAT)
}

// Check the first and last stored tiles and corresponding scale lanes of
// every published projection, including those outside the full matrix panel.
fn boundary_tiles(code: usize, file: &mut File, trellis: &Tensor, scales: &Tensor) -> Result<()> {
    let mut raw = vec![0; if code == 10325 { 80 } else { 112 }];
    let mut lanes = [0; 32];
    for last in [false, true] {
        let mut read = |t: &Tensor, buf: &mut [u8]| -> Result<()> {
            let offset = if last {
                t.byte_length
                    .checked_sub(buf.len() as u64)
                    .context("short field")?
            } else {
                0
            };
            file.seek(SeekFrom::Start(t.byte_offset + offset))?;
            file.read_exact(buf)?;
            Ok(())
        };
        read(trellis, &mut raw)?;
        read(scales, &mut lanes)?;
        let scales = reference::halves(&lanes);
        let wr = reference::decode(code as i32, &raw, 16, &scales);
        if code == 10325 {
            check_q325(&raw, &scales, &wr);
            let legacy = reference::decode(25, &raw, 16, &scales);
            assert_ne!(legacy, wr);
        } else {
            check_flat(&raw, &scales, &wr);
        }
    }
    Ok(())
}

// Frozen layer boundaries from the published shard headers.
const Q3_BANKS: [(&str, usize, usize); 3] = [
    ("experts-00001-of-00003.safetensors", 0, 13),
    ("experts-00002-of-00003.safetensors", 14, 27),
    ("experts-00003-of-00003.safetensors", 28, 39),
];

#[test]
#[ignore = "requires Qwen4 K2P5 Q3 MC snapshot"]
fn q3_snapshot_views() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("HF_HOME").unwrap())
        .join("hub/models--wrldsuksgo2mars--Qwen4-35B-A3B-FITQp-K2P5-MC/snapshots/42b3b3c41c70c0eb020454554a82367d8947b451");
    check_views(&root, true, 10325)
}

const BANKS: [(&str, usize, usize); 4] = [
    ("experts-00001-of-00004.safetensors", 0, 12),
    ("experts-00002-of-00004.safetensors", 13, 25),
    ("experts-00003-of-00004.safetensors", 26, 32),
    ("experts-00004-of-00004.safetensors", 33, 39),
];

// The released encoder declares the same geometry for backbone and MTP.
// Pin these shapes independently of inferred storage and block widths.
fn published_geometry(stem: &str) -> Result<(usize, usize, usize)> {
    match stem.rsplit_once('.').context("missing projection")?.1 {
        "down_proj" => Ok((512, 2048, 128)),
        "gate_proj" | "up_proj" => Ok((2048, 512, 2048)),
        _ => anyhow::bail!("unexpected published projection {stem}"),
    }
}

#[test]
#[ignore = "requires tiny FITQ Q3 2.5 MC package"]
fn tiny_q3_half_views() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("FITQ_3P5_SAMPLES").unwrap()).join("pkg-flat-2p5");
    check_views(&root, false, 10325)
}

fn check_views(root: &Path, published: bool, code: usize) -> Result<()> {
    let mut shards = BTreeMap::new();
    let backbone = if published { 40 * 256 * 3 } else { 480 };
    let compact = if published { 256 * 3 } else { 96 };
    let tile_bytes = if code == 10325 { 80 } else { 112 };
    let banks = if published && code == 10325 {
        Q3_BANKS.as_slice()
    } else if published {
        BANKS.as_slice()
    } else {
        &[(BACKBONE, 0, 4)]
    };
    for name in banks.iter().map(|b| b.0).chain([DRAFT]) {
        shards.insert(name, Shard::open(&root.join(name))?);
    }
    for (view, suffix, draft) in [
        ("original", "", 0),
        ("k6-compact", ".k6", compact),
        ("k8-compact", ".k8", compact),
    ] {
        let path = root.join(format!("model{suffix}.safetensors.index.json"));
        let raw: Value = serde_json::from_slice(&fs::read(path)?)?;
        let index = &raw["weight_map"];
        let mut remaining = index.as_object().unwrap().clone();
        remaining.retain(|name, _| name.contains(".mlp.experts."));
        // Original keeps two fused native draft tensors instead of the
        // individual compact FITQ fields. Account for precisely those keys.
        if view == "original" {
            for field in ["down_proj", "gate_up_proj"] {
                let key = format!("mtp.layers.0.mlp.experts.{field}");
                assert_eq!(
                    remaining.remove(&key).unwrap(),
                    if published {
                        "original-00002-of-00002.safetensors"
                    } else {
                        "original-00001-of-00001.safetensors"
                    }
                );
            }
        }
        assert_eq!(remaining.len(), (backbone + draft) * 5);
        let mut fields = BTreeMap::new();
        let mut actual = BTreeMap::<String, Layer>::new();
        let planned = visit_view(&root, view, |shard, h, id| {
            ensure!(
                remaining.remove(&h.name).is_some(),
                "duplicate or unselected {}",
                h.name
            );
            let expected = if h.name.starts_with("mtp.") {
                DRAFT
            } else if published {
                let layer = h
                    .name
                    .split('.')
                    .nth(3)
                    .context("missing layer")?
                    .parse::<usize>()?;
                banks
                    .iter()
                    .find(|(_, lo, hi)| (*lo..=*hi).contains(&layer))
                    .context("unknown backbone layer")?
                    .0
            } else {
                BACKBONE
            };
            ensure!(shard == expected, "unexpected physical bank for {}", h.name);
            shards[shard].check(index, shard, h, id, code)?;
            let (layer, _) = h.name.split_once(".experts.").unwrap();
            let entry = actual.entry(layer.to_owned()).or_default();
            let (stem, suffix) = h.name.rsplit_once('.').unwrap();
            if published {
                let (n, m, rin) = published_geometry(stem)?;
                let shape: &[usize] = match suffix {
                    "trellis" => &[n / 16, m / 16, tile_bytes / 2],
                    "suh" => &[n / rin, rin],
                    "svh" => &[m / 128, 128],
                    "fitq_srow" => &[m],
                    "fitq" => &[],
                    _ => anyhow::bail!("unexpected field {}", h.name),
                };
                ensure!(h.shape == shape, "wrong published shape for {}", h.name);
            }
            let counter = match suffix {
                "trellis" => &mut entry.trellis,
                "suh" | "svh" => &mut entry.signs,
                "fitq_srow" => &mut entry.row_scales,
                "fitq" => {
                    entry.codes = vec![id];
                    &mut entry.markers
                }
                _ => anyhow::bail!("unexpected field {}", h.name),
            };
            *counter += h.byte_length;
            entry.stored_bytes += h.byte_length;
            *entry.bytes_by_code.entry(code).or_default() += h.byte_length;
            fields.insert(h.name.clone(), h.clone());
            Ok(())
        })?;
        assert!(remaining.is_empty());
        assert_eq!(actual, planned);

        if code == 10325 {
            for layer in planned.values() {
                assert_eq!(layer.codes, [10325]);
                if !published {
                    assert_eq!(layer.stored_bytes, 96 * (64 * 80 + 128 * 6 + 4));
                }
                assert_eq!(layer.occupied_tiers([10325, 1033])?, [true, false]);
                assert_eq!(layer.occupied_tiers([1032, 10325])?, [false, true]);
                for pair in [
                    [25, 1033],
                    [1032, 25],
                    [25, 10325],
                    [10325, 25],
                    [10325, 10325],
                ] {
                    assert!(layer.occupied_tiers(pair).is_err());
                }
            }
        }
        if view == "k6-compact" {
            let key = "mtp.layers.0.mlp.experts.0.up_proj.trellis";
            let h = &fields[key];
            let neighbor = &fields["mtp.layers.0.mlp.experts.1.up_proj.trellis"];
            let bank = &shards[DRAFT];
            let wrong = index["lm_head.trellis"].as_str().unwrap();
            assert!(bank.check(index, wrong, h, code, code).is_err());
            assert!(bank.check(index, DRAFT, h, 4, code).is_err());
            let mut moved = h.clone();
            assert_eq!(moved.byte_length, neighbor.byte_length);
            moved.byte_offset = neighbor.byte_offset;
            assert!(bank.check(index, DRAFT, &moved, code, code).is_err());
            let mut short = h.clone();
            short.byte_length -= 1;
            assert!(bank.check(index, DRAFT, &short, code, code).is_err());
            bank.check(index, DRAFT, h, code, code)?;
        }

        let refs = fields.iter().map(|(k, h)| (k.as_str(), h)).collect();
        let mut counts = [0; 2];
        let mut worst = 0f64;
        let mut decoded = 0;
        let mut boundary = 0;
        for name in fields.keys() {
            if let Some(stem) = name.strip_suffix(".fitq") {
                let shard = index[name].as_str().unwrap();
                let file = &mut shards.get_mut(shard).unwrap().file;
                counts[usize::from(shard == DRAFT)] += 1;
                let geometry = if published {
                    // Shared backbone and compact draft each need one numerical pass.
                    if view == "k8-compact" || (view == "k6-compact" && shard != DRAFT) {
                        continue;
                    }
                    boundary_tiles(
                        code,
                        file,
                        &fields[&format!("{stem}.trellis")],
                        &fields[&format!("{stem}.fitq_srow")],
                    )?;
                    boundary += 2;
                    let (prefix, tail) = stem.split_once(".mlp.experts.").unwrap();
                    let layer = prefix.rsplit_once('.').unwrap().1.parse::<usize>()?;
                    let expert = tail.split_once('.').unwrap().0.parse::<usize>()?;
                    let (lo, hi) = if shard == DRAFT {
                        (0, 0)
                    } else {
                        let (_, lo, hi) = banks.iter().find(|b| b.0 == shard).unwrap();
                        (*lo, *hi)
                    };
                    if (layer, expert) != (lo, 0) && (layer, expert) != (hi, 255) {
                        continue;
                    }
                    published_geometry(stem)?
                } else {
                    (128, 128, 128)
                };
                worst = worst.max(projection(file, &refs, stem, code as i32, geometry)?);
                decoded += 1;
            }
        }
        assert_eq!(counts, [backbone, draft]);
        let bytes = actual.values().map(|layer| layer.stored_bytes).sum::<u64>();
        if published {
            assert_eq!(
                decoded,
                match view {
                    "original" => 6 * banks.len(),
                    "k6-compact" => 6,
                    _ => 0,
                }
            );
            // 4,096 tiles, 2,560 signs, output scales and one i32 per projection.
            let layer_bytes =
                256 * (3 * (4096 * tile_bytes as u64 + 2560 * 2 + 4) + (512 + 512 + 2048) * 2);
            assert!(
                actual
                    .values()
                    .all(|layer| layer.stored_bytes == layer_bytes)
            );
        }
        let rotation = if decoded == 0 {
            "shared".to_owned()
        } else {
            format!("{worst:e}")
        };
        println!(
            "{view} fields={} bytes={bytes} backbone={backbone} draft={draft} boundary_tiles={boundary} full_matrices={decoded} max_abs={rotation}",
            fields.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the encoder's three mixed MC packages"]
fn mixed_views() -> Result<()> {
    let samples = PathBuf::from(std::env::var_os("FITQ_3P5_SAMPLES").unwrap());
    for (package, high, high_rate) in [
        ("pkg-mix-3-4", 4, 4.0),
        ("pkg-mix-3-3p5-at-3p125", 10235, 3.5),
        ("pkg-mix-3-3p5-at-3p25", 10235, 3.5),
    ] {
        let root = samples.join(package);
        let widths: Value = serde_json::from_slice(&fs::read(root.join("WIDTHS.json"))?)?;
        for view in ["original", "k6-compact", "k8-compact"] {
            let mut counts = [0usize; 2];
            let mut expected = 0;
            let mut by_layer = BTreeMap::<String, BTreeMap<usize, u64>>::new();
            let mut fields = BTreeMap::new();
            let mut matrices = Vec::new();
            let layers = visit_view(&root, view, |shard, h, id| {
                fields.insert(h.name.clone(), h.clone());
                let Some(stem) = h.name.strip_suffix(".trellis") else {
                    return Ok(());
                };
                let rate = if stem.starts_with("mtp.") {
                    high_rate
                } else {
                    widths[stem].as_f64().context("missing encoder width")?
                };
                assert!(rate == 3.0 || rate == high_rate);
                let tier = usize::from(rate == high_rate);
                assert_eq!(id, [1033, high][tier]);
                counts[tier] += 1;
                // Tiny mixed experts are 256 × 128, transposed for down.
                let outputs = if stem.ends_with(".down_proj") {
                    256
                } else {
                    128
                };
                let bytes = 128 * (rate * 32.) as u64 + 2 * (256 + 128 + outputs) + 4;
                expected += bytes;
                let layer = stem.split_once(".experts.").unwrap().0.to_owned();
                let totals = by_layer.entry(layer).or_default();
                *totals.entry([1033, high][tier]).or_default() += bytes;
                if view == "k6-compact" {
                    matrices.push((shard.to_owned(), stem.to_owned(), id));
                }
                Ok(())
            })?;
            assert_eq!(
                counts.iter().sum::<usize>(),
                if view == "original" { 480 } else { 576 }
            );
            assert_eq!(by_layer.len(), layers.len());
            for (name, layer) in &layers {
                assert_eq!(layer.bytes_by_code, by_layer[name]);
                assert_eq!(
                    layer.occupied_tiers([1033, high])?,
                    [!name.starts_with("mtp."), true]
                );
            }
            assert_eq!(
                layers.values().map(|l| l.stored_bytes).sum::<u64>(),
                expected
            );
            let refs = fields.iter().map(|(k, h)| (k.as_str(), h)).collect();
            let mut files = BTreeMap::new();
            let mut worst = 0.0_f64;
            for (shard, stem, id) in matrices {
                if !files.contains_key(&shard) {
                    files.insert(shard.clone(), File::open(root.join(&shard))?);
                }
                let geometry = if stem.ends_with(".down_proj") {
                    (128, 256, 128)
                } else {
                    (256, 128, 256)
                };
                worst = worst.max(projection(
                    files.get_mut(&shard).unwrap(),
                    &refs,
                    &stem,
                    id as i32,
                    geometry,
                )?);
            }
            let rotation = if view == "k6-compact" {
                format!("{worst:e}")
            } else {
                "shared".to_owned()
            };
            println!("{package} {view} counts={counts:?} bytes={expected} max_abs={rotation}");
        }
    }
    Ok(())
}
