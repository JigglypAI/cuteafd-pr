//! Private pre-weight check. Run this test binary alone with two reserved RTX GPUs,
//! CUTEAFD_DEPLOYMENT_TEST_HF_HOME, the matching CUTEAFD_NATIVE_LIB and
//! CUTEAFD_PROGRAM_MANIFEST, and CUTEAFD_LING_VISION_PEERS in serve order.
//! Spark capacity comes from the shared idle census. No Spark is contacted.
use anyhow::{ensure, Result};
use clap::Parser;
use cuteafd_family_ling3::families::ling3::{serve::ServeArgs, startup};
use cuteafd_ffi::vision::NativeVision;
use cuteafd_loader_ling3::families::ling3::workspace;
use cuteafd_loader_placement::{placement::planner as p, serving_capacity::spark_memory};
use std::{collections::BTreeSet, env, path::PathBuf};

const REVISION: &str = "e3042e5f03c61d012b1574a0956bb03b16f464fc";

#[derive(Parser)]
struct Launch {
    #[command(flatten)]
    args: ServeArgs,
}

#[test]
#[ignore = "requires two RTX GPUs, official Ling FP8 snapshot and installed vision kit"]
fn official_still_pre_weight_placement() -> Result<()> {
    let snapshot = PathBuf::from(env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?)
        .join("hub/models--inclusionAI--Ling-3.2-flash/snapshots")
        .join(REVISION);
    let args = Launch::try_parse_from([
        "still-startup",
        "--snapshot",
        snapshot.to_str().unwrap(),
        "--manifest",
        &env::var("CUTEAFD_PROGRAM_MANIFEST")?,
        "--peers",
        &env::var("CUTEAFD_LING_VISION_PEERS")?,
        "--split-device",
        "1",
        "--max-sequences",
        "16",
    ])?
    .args;
    let mut hosts = BTreeSet::new();
    for peer in &args.peers {
        let host = spark_memory::normalize_host_identity(&peer.to_string())?;
        spark_memory::census_parts(&host)?;
        ensure!(hosts.insert(host), "duplicate physical Spark for {peer}");
    }
    ensure!(!hosts.is_empty(), "Spark-first test requires expert peers");

    let startup::StillQualification {
        plan,
        location,
        processor,
        tower,
    } = startup::qualify_still(&args, REVISION)?;
    assert_eq!(
        location,
        p::Location {
            device: p::Device::Spark(0),
            domain: p::Domain::Managed
        }
    );
    let preparer = processor.preparer();
    assert_eq!(preparer.encoder(), tower.encoder_id(REVISION, 121));
    assert_eq!(
        preparer.config().max_image_tokens,
        tower.native.max_tokens as usize
    );

    let native = NativeVision::required(&args.native_lib, &tower.native)?;
    let prefill = plan.decisions.prefill;
    let uploads = workspace::image_uploads(
        tower.native.output_width as usize,
        prefill.rows,
        prefill.waves,
    )?;
    for (id, owner, bytes) in [
        ("ling3.vision.weights", location, native.weights),
        (
            "ling3.vision.scratch",
            location,
            native.scratch + native.blas_workspace,
        ),
        (
            workspace::IMAGE_UPLOAD_OWNER,
            p::Location::PINNED,
            uploads.capacity_bytes()? as u64,
        ),
    ] {
        let charges = plan
            .facts
            .allocations
            .iter()
            .filter(|a| a.id == id)
            .map(|a| (a.location, a.bytes))
            .collect::<Vec<_>>();
        assert_eq!(charges, [(owner, bytes)], "{id}");
        eprintln!("planned {id} on {owner:?}: {bytes} bytes");
    }
    for rank in 0..2 {
        let gpu = p::Location::coordinator(rank);
        let budget = plan
            .budgets
            .iter()
            .find(|b| b.locations.contains(&gpu))
            .expect("missing RTX budget");
        ensure!(
            matches!(budget.baseline, p::Baseline::Sampled { phase: p::Phase::Load, free, .. } if free > 0),
            "missing pre-weight CUDA sample for rank {rank}"
        );
        eprintln!("{} {:?}", budget.id, budget.baseline);
    }
    Ok(())
}
