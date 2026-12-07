//! One `serve` and one `golden` for every family. The family comes from the
//! checkpoint (`cuteafd_loader::plan::family::detect` on `--snapshot`) or from
//! `--family`; the remaining arguments go to that family's command, which keeps
//! its own options (`cuteafd serve --family glm5 --help`). The per-family
//! commands (`serve-glm`, `glm-golden`, ...) stay as hidden aliases.
use anyhow::{bail, Context, Result};
use clap::{CommandFactory, Parser};
use std::path::{Path, PathBuf};

/// Family id, its serve command and its golden comparison (if any).
pub(crate) const FAMILIES: &[(&str, &str, Option<&str>)] = &[
    ("deepseek_v41", "serve-native", Some("v41-golden")),
    ("deepseek_v4", "serve-dsv4", Some("dsv4-golden")),
    ("glm5", "serve-glm", Some("glm-golden")),
    ("glm5_flash", "serve-glmf", Some("glmf-golden")),
    ("mimo_v2", "serve-mimo", Some("mimo-golden")),
    ("qwen4", "serve-qwen4", Some("qwen4-golden")),
    ("qwen4_moe", "serve-qwen4", Some("qwen4-golden")),
    ("qwen3_5", "serve-qwen35", Some("qwen35-golden")),
    ("kimi_k3", "serve-kimi", Some("kimi-golden")),
    ("step5", "serve-step5", Some("step5-golden")),
    ("muse_spark", "serve-muse", Some("muse-golden")),
    ("minimax_m3", "serve-minimax", Some("minimax-golden")),
    ("inkling2", "serve-inkling2", Some("inkling2-golden")),
    ("inkling2_mini", "serve-inkling2-mini", Some("inkling2-mini-golden")),
    ("hy4_flash", "serve-hy4f", Some("hy4f-golden")),
    ("hy4", "serve-hy4", Some("hy4-golden")),
    ("ernie55_flash", "serve-ernie55f", None),
    ("ergo", "serve-ergo", Some("ergo-golden")),
    ("lfm3", "serve-lfm3", Some("lfm3-golden")),
];

#[derive(Debug, clap::Args)]
#[command(disable_help_flag = true)]
pub(crate) struct FamilyArgs {
    /// Family id: deepseek_v41, deepseek_v4, glm5, glm5_flash, mimo_v2, qwen4, qwen4_moe, qwen3_5, kimi_k3, step5, muse_spark, minimax_m3, inkling2, ernie55_flash, ergo or lfm3.
    /// Detected from --snapshot's config.json when omitted.
    #[arg(long)]
    pub(crate) family: Option<String>,
    /// The family command's options; `--family ID --help` lists them.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub(crate) args: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Serve,
    Golden,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Serve => "serve",
            Kind::Golden => "golden",
        }
    }
}

/// Clap schema for the checkpoint view & manifest options inspected before
/// dispatching generic `serve`/`golden` to a family command. Reuses the exact
/// `CoreViewArgs` and `EXLR8_MANIFEST` env contract of the family commands and
/// `plan` so auto-detection and command re-parsing cannot disagree.
#[derive(Debug, Parser)]
#[command(no_binary_name = true, disable_help_flag = true, disable_version_flag = true)]
struct DetectionCli {
    #[arg(long)]
    snapshot: Option<PathBuf>,
    #[command(flatten)]
    attention: crate::cli::CoreViewArgs,
    #[arg(long, env = "EXLR8_MANIFEST")]
    exlr8_manifest: Option<String>,
}

/// Extract `--snapshot`, `--core-view`, and `--exlr8-manifest` tokens (plus
/// top-level `-h`/`--help`) appearing before `--` (end-of-options), leaving
/// option syntax, missing values, repeated-flag rejection, and env fallbacks
/// entirely to clap's [`DetectionCli`] parser.
fn extract_detection_argv(args: &[String]) -> (Vec<&str>, bool) {
    let mut out = Vec::new();
    let mut wants_help = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            break;
        }
        if arg == "-h" || arg == "--help" {
            wants_help = true;
            i += 1;
            continue;
        }
        if matches!(arg, "--snapshot" | "--core-view" | "--exlr8-manifest") {
            out.push(arg);
            if let Some(next) = args.get(i + 1).map(String::as_str) {
                if !next.starts_with('-') {
                    out.push(next);
                    i += 2;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if arg.starts_with("--snapshot=")
            || arg.starts_with("--core-view=")
            || arg.starts_with("--exlr8-manifest=")
        {
            out.push(arg);
        }
        i += 1;
    }
    (out, wants_help)
}

fn parse_detection(args: &[String]) -> Result<(DetectionCli, bool)> {
    let (filtered, wants_help) = extract_detection_argv(args);
    let parsed = DetectionCli::try_parse_from(filtered)
        .map_err(|err| anyhow::anyhow!("{err}"))?;
    Ok((parsed, wants_help))
}

/// The family id of the checkpoint at `snapshot`.
pub(crate) fn detect(snapshot: &Path, exlr8_manifest: Option<&str>) -> Result<&'static str> {
    detect_view(&cuteafd_loader::plan::checkpoint::CheckpointView::select_with_manifest(
        snapshot,
        cuteafd_loader::plan::checkpoint::CoreView::Original,
        exlr8_manifest,
    )?)
}

fn detect_view(view: &cuteafd_loader::plan::checkpoint::CheckpointView) -> Result<&'static str> {
    let snapshot = view.snapshot();
    let checkpoint = cuteafd_loader::plan::Checkpoint::inventory_view(view)
        .with_context(|| format!("reading {}", snapshot.display()))?;
    let family = cuteafd_loader::plan::family::detect(&checkpoint)
        .with_context(|| format!("{}: no supported family (run `cuteafd plan` on it)", snapshot.display()))?;
    Ok(family.id())
}

/// The argv of the family command this `serve`/`golden` invocation stands for,
/// or None after printing help.
pub(crate) struct ResolvedFamily {
    pub argv: Vec<String>,
    pub view: Option<cuteafd_loader::plan::checkpoint::CheckpointView>,
}

pub(crate) fn resolve(kind: Kind, args: FamilyArgs) -> Result<Option<ResolvedFamily>> {
    let (family, view) = if let Some(family) = args.family {
        (family, None)
    } else {
        let (detection, wants_help) = parse_detection(&args.args)?;
        match detection.snapshot.as_deref() {
            Some(snapshot) => {
                // Detection and the eventual family command consume this same immutable bundle.
                let view = detection
                    .attention
                    .select_with_manifest(snapshot, detection.exlr8_manifest.as_deref())?;
                detection.attention.validate_view(&view)?;
                let family = detect_view(&view)?.to_string();
                (family, Some(view))
            }
            None if wants_help || args.args.is_empty() => {
                let mut cli = crate::cli::Cli::command();
                cli.find_subcommand_mut(kind.name()).expect("subcommand").print_long_help()?;
                println!("\nFamilies:");
                for (id, serve, golden) in FAMILIES {
                    let command = match kind {
                        Kind::Serve => Some(*serve),
                        Kind::Golden => *golden,
                    };
                    if let Some(command) = command {
                        println!("  {id:<14} {command}");
                    }
                }
                return Ok(None);
            }
            None => bail!("cuteafd {}: pass --snapshot DIR (the family is read from it) or --family ID", kind.name()),
        }
    };
    let Some(&(_, serve, golden)) = FAMILIES.iter().find(|(id, _, _)| *id == family) else {
        bail!("unknown family {family}; known: {}",
            FAMILIES.iter().map(|(id, ..)| *id).collect::<Vec<_>>().join(", "));
    };
    let command = match kind {
        Kind::Serve => serve,
        Kind::Golden => golden.with_context(|| format!("family {family} has no golden comparison"))?,
    };
    tracing::info!(family, command, "cuteafd {}", kind.name());
    Ok(Some(ResolvedFamily { argv: ["cuteafd", command].into_iter().map(String::from).chain(args.args).collect(), view }))
}

#[cfg(test)]
fn argv(kind: Kind, args: FamilyArgs) -> Result<Option<Vec<String>>> {
    resolve(kind, args).map(|result| result.map(|resolved| resolved.argv))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(family: Option<&str>, rest: &[&str]) -> FamilyArgs {
        FamilyArgs { family: family.map(String::from), args: rest.iter().map(|s| s.to_string()).collect() }
    }

    #[test]
    fn minimax_public_dispatch_preserves_family_arguments() {
        let golden = argv(Kind::Golden, args(Some("minimax_m3"), &["--nll"])).unwrap().unwrap();
        assert_eq!(golden, ["cuteafd", "minimax-golden", "--nll"]);
        let serve = argv(Kind::Serve, args(Some("minimax_m3"), &["--device", "1"])).unwrap().unwrap();
        assert_eq!(serve, ["cuteafd", "serve-minimax", "--device", "1"]);
    }

    #[test]
    fn inkling_public_dispatch_preserves_family_arguments() {
        assert_eq!(argv(Kind::Golden, args(Some("inkling2"), &["--nll"])).unwrap().unwrap(),
            ["cuteafd", "inkling2-golden", "--nll"]);
        assert_eq!(argv(Kind::Serve, args(Some("inkling2"), &["--device", "1"])).unwrap().unwrap(),
            ["cuteafd", "serve-inkling2", "--device", "1"]);
        assert_eq!(argv(Kind::Golden, args(Some("inkling2_mini"), &["--nll"])).unwrap().unwrap(),
            ["cuteafd", "inkling2-mini-golden", "--nll"]);
        assert_eq!(argv(Kind::Serve, args(Some("inkling2_mini"), &["--device", "1"])).unwrap().unwrap(),
            ["cuteafd", "serve-inkling2-mini", "--device", "1"]);
    }

    #[test]
    fn hy4_public_dispatch_preserves_family_arguments() {
        assert_eq!(argv(Kind::Golden, args(Some("hy4_flash"), &["--nll"])).unwrap().unwrap(),
            ["cuteafd", "hy4f-golden", "--nll"]);
        assert_eq!(argv(Kind::Serve, args(Some("hy4_flash"), &["--device", "0", "--split-device", "1"])).unwrap().unwrap(),
            ["cuteafd", "serve-hy4f", "--device", "0", "--split-device", "1"]);
    }

    #[test]
    fn lfm3_public_dispatch_preserves_family_arguments() {
        assert_eq!(
            argv(Kind::Golden, args(Some("lfm3"), &["--window", "a00"])).unwrap().unwrap(),
            ["cuteafd", "lfm3-golden", "--window", "a00"]
        );
        assert_eq!(
            argv(Kind::Serve, args(Some("lfm3"), &["--device", "0", "--split-device", "1"])).unwrap().unwrap(),
            ["cuteafd", "serve-lfm3", "--device", "0", "--split-device", "1"]
        );
    }

    #[test]
    fn family_flag_selects_the_command_and_forwards_everything_else() {
        let argv = argv(Kind::Serve, args(Some("glm5_flash"), &["--port", "9"])).unwrap().unwrap();
        assert_eq!(argv, ["cuteafd", "serve-glmf", "--port", "9"]);
        let argv = argv_golden("qwen4");
        assert_eq!(argv[1], "qwen4-golden");
        assert_eq!(argv_golden("deepseek_v41")[1], "v41-golden");
        assert_eq!(argv_golden("step5")[1], "step5-golden");
        assert_eq!(argv_golden("qwen3_5")[1], "qwen35-golden");
        assert_eq!(argv_golden("hy4")[1], "hy4-golden");
        assert_eq!(super::argv(Kind::Serve, args(Some("qwen3_5"), &["--snapshot", "/m"]))
            .unwrap().unwrap(), ["cuteafd", "serve-qwen35", "--snapshot", "/m"]);
        assert_eq!(super::argv(Kind::Serve, args(Some("step5"), &["--snapshot", "/m"]))
            .unwrap().unwrap(), ["cuteafd", "serve-step5", "--snapshot", "/m"]);
        assert_eq!(super::argv(Kind::Serve, args(Some("hy4"), &["--snapshot", "/m"]))
            .unwrap().unwrap(), ["cuteafd", "serve-hy4", "--snapshot", "/m"]);
        assert!(super::argv(Kind::Serve, args(Some("nope"), &[])).is_err());
    }

    fn argv_golden(family: &str) -> Vec<String> {
        super::argv(Kind::Golden, args(Some(family), &["--golden", "/g"])).unwrap().unwrap()
    }

    #[test]
    fn memory_policy_is_global_and_survives_family_forwarding() {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "--gpu-memory-cap", "32GiB", "--family-reserve", "1GiB",
            "serve", "--family", "qwen4", "--snapshot", "/m"]).unwrap();
        assert_eq!((cli.memory.gpu_memory_cap, cli.memory.family_reserve), (Some(32 << 30), Some(1 << 30)));
        let crate::cli::Commands::Serve(args) = cli.command else { panic!("serve") };
        let argv = argv(Kind::Serve, args).unwrap().unwrap();
        let mut argv = argv;
        argv.extend(["--native-lib".into(), "/lib.so".into(), "--gpu-memory-cap".into(), "32GiB".into()]);
        let forwarded = crate::cli::Cli::try_parse_from(argv).unwrap();
        assert_eq!(forwarded.memory.gpu_memory_cap, Some(32 << 30));
        for (_, serve, _) in FAMILIES {
            let mut argv = vec!["cuteafd", *serve, "--snapshot", "/m", "--native-lib", "/lib.so",
                "--gpu-memory-cap", "32GiB"];
            if matches!(*serve, "serve-native" | "serve-mimo" | "serve-glm" | "serve-dsv4") {
                argv.extend(["--peers", "127.0.0.1:9,127.0.0.1:10"]);
            }
            if matches!(*serve, "serve-step5" | "serve-muse") {
                argv.extend(["--peers", "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4"]);
            }
            let cli = crate::cli::Cli::try_parse_from(argv).unwrap();
            assert_eq!(cli.memory.gpu_memory_cap, Some(32 << 30), "{serve}");
        }
    }

    #[test]
    fn resident_weight_budget_survives_generic_family_forwarding() {
        use clap::Parser;
        for (command, kind) in [("serve", Kind::Serve), ("golden", Kind::Golden)] {
            let cli = crate::cli::Cli::try_parse_from(["cuteafd", "--coordinator-weight-budget-gib", "73",
                command, "--family", "kimi_k3", "--snapshot", "/m"]).unwrap();
            let initial = cli.coordinator_weight_budget_gib;
            let args = match cli.command {
                crate::cli::Commands::Serve(args) | crate::cli::Commands::Golden(args) => args,
                _ => panic!("generic family command"),
            };
            let mut forwarded = argv(kind, args).unwrap().unwrap();
            forwarded.extend(["--native-lib".into(), "/lib.so".into()]);
            if command == "golden" {
                forwarded.extend(["--nll".into(), "--golden".into(), "/g".into(),
                    "--save-logits".into(), "/logits".into()]);
            }
            let family = crate::cli::Cli::try_parse_from(forwarded.clone()).unwrap();
            assert_eq!(family.coordinator_weight_budget_gib.or(initial), Some(73.0));
            forwarded.extend(["--coordinator-weight-budget-gib".into(), "71".into()]);
            let family = crate::cli::Cli::try_parse_from(forwarded).unwrap();
            assert_eq!(family.coordinator_weight_budget_gib.or(initial), Some(71.0));
        }
    }

    #[test]
    fn snapshot_is_found_in_either_spelling() -> Result<()> {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(parse_detection(&a(&["--port", "1", "--snapshot", "/x"]))?.0.snapshot.as_deref(), Some(Path::new("/x")));
        assert_eq!(parse_detection(&a(&["--snapshot=/y"]))?.0.snapshot.as_deref(), Some(Path::new("/y")));
        assert_eq!(parse_detection(&a(&["--snapshots", "/z"]))?.0.snapshot, None);
        assert_eq!(parse_detection(&a(&["--", "--snapshot", "/ignored"]))?.0.snapshot, None);
        assert!(!parse_detection(&a(&["--", "--help"]))?.1);
        Ok(())
    }

    #[test]
    fn every_family_command_parses() {
        let cli = crate::cli::Cli::command();
        for (_, serve, golden) in FAMILIES {
            assert!(cli.find_subcommand(serve).is_some(), "{serve}");
            if let Some(golden) = golden {
                assert!(cli.find_subcommand(golden).is_some(), "{golden}");
            }
        }
    }

    #[test]
    fn native_exlr8_v4_family_autodetect_honors_manifest_and_refuses_omission() -> Result<()> {
        let dir = tempfile::tempdir()?;
        crate::test_support::seed_synthetic_kimi_exlr8_v4(dir.path())?;
        let snap = dir.path().to_str().unwrap();

        // Both `--exlr8-manifest k1p5` and `--exlr8-manifest=k1p5` detect kimi_k3 without `--family`.
        let separate = resolve(Kind::Serve, args(None, &["--snapshot", snap, "--exlr8-manifest", "k1p5"]))?
            .expect("resolved serve");
        assert_eq!(separate.argv, ["cuteafd", "serve-kimi", "--snapshot", snap, "--exlr8-manifest", "k1p5"]);
        assert!(separate.view.as_ref().is_some_and(|v| v.is_native_exlr8_v4()));

        let equals = resolve(Kind::Serve, args(None, &[&format!("--snapshot={snap}"), "--exlr8-manifest=k1p5"]))?
            .expect("resolved serve with equals");
        assert_eq!(equals.argv, ["cuteafd", "serve-kimi", &format!("--snapshot={snap}"), "--exlr8-manifest=k1p5"]);
        assert!(equals.view.as_ref().is_some_and(|v| v.is_native_exlr8_v4()));

        let golden = resolve(Kind::Golden, args(None, &["--snapshot", snap, "--exlr8-manifest", "k1p5"]))?
            .expect("resolved golden");
        assert_eq!(golden.argv, ["cuteafd", "kimi-golden", "--snapshot", snap, "--exlr8-manifest", "k1p5"]);
        assert!(golden.view.as_ref().is_some_and(|v| v.is_native_exlr8_v4()));

        // Direct `detect` honors manifest and refuses omission.
        assert_eq!(detect(dir.path(), Some("k1p5"))?, "kimi_k3");
        let err = detect(dir.path(), None).unwrap_err();
        assert!(err.to_string().contains("--exlr8-manifest k1p5"), "{err:#}");

        // Omitting `--exlr8-manifest` still fails closed.
        let err = resolve(Kind::Serve, args(None, &["--snapshot", snap])).err().expect("missing manifest must fail");
        assert!(err.to_string().contains("--exlr8-manifest k1p5"), "{err:#}");

        // Missing value or flag-like value after `--exlr8-manifest` fails with clap's exact error.
        for bad in [
            vec!["--snapshot", snap, "--exlr8-manifest"],
            vec!["--snapshot", snap, "--exlr8-manifest", "--device", "0"],
        ] {
            let err = resolve(Kind::Serve, args(None, &bad)).err().expect("missing value");
            assert!(err.to_string().contains("a value is required for '--exlr8-manifest"), "{err:#}");
        }

        // End-of-options `--` terminator stops flag scanning: `--exlr8-manifest` after `--` is NOT parsed.
        let err = resolve(Kind::Serve, args(None, &["--snapshot", snap, "--", "--exlr8-manifest", "k1p5"]))
            .err()
            .expect("post-terminator --exlr8-manifest must not be parsed as an option");
        assert!(err.to_string().contains("--exlr8-manifest k1p5"), "{err:#}");

        // Repeated `--exlr8-manifest` or `--core-view` fails identically to clap's family command parser.
        let err = resolve(
            Kind::Serve,
            args(None, &["--snapshot", snap, "--exlr8-manifest", "k1p5", "--exlr8-manifest", "other"]),
        )
        .err()
        .expect("repeated --exlr8-manifest must fail");
        assert!(err.to_string().contains("cannot be used multiple times"), "{err:#}");
        let direct_err = crate::cli::Cli::try_parse_from([
            "cuteafd", "serve-kimi", "--snapshot", snap, "--native-lib", "/lib.so",
            "--exlr8-manifest", "k1p5", "--exlr8-manifest", "other",
        ])
        .unwrap_err();
        assert!(direct_err.to_string().contains("cannot be used multiple times"), "{direct_err}");

        let err = resolve(
            Kind::Serve,
            args(None, &["--snapshot", snap, "--core-view", "original", "--core-view", "k8-compact"]),
        )
        .err()
        .expect("repeated --core-view must fail");
        assert!(err.to_string().contains("cannot be used multiple times"), "{err:#}");
        Ok(())
    }

    #[test]
    fn exlr8_manifest_env_parity_across_family_detection_serve_golden_and_plan() -> Result<()> {
        // 1. Metadata parity: DetectionCli and every EXLR8-capable subcommand bind EXLR8_MANIFEST.
        let detection_cmd = DetectionCli::command();
        assert_eq!(
            detection_cmd
                .get_arguments()
                .find(|a| a.get_id() == "exlr8_manifest")
                .and_then(|a| a.get_env())
                .and_then(|s| s.to_str()),
            Some("EXLR8_MANIFEST")
        );
        assert_eq!(
            detection_cmd
                .get_arguments()
                .find(|a| a.get_id() == "core_view")
                .and_then(|a| a.get_env())
                .and_then(|s| s.to_str()),
            Some("CUTEAFD_CORE_VIEW")
        );
        let cli_cmd = crate::cli::Cli::command();
        for sub in [
            "plan",
            "serve-kimi",
            "kimi-golden",
            "serve-glm",
            "glm-golden",
            "serve-glmf",
            "glmf-golden",
            "expertd-native",
        ] {
            let cmd = cli_cmd.find_subcommand(sub).unwrap_or_else(|| panic!("missing {sub}"));
            assert_eq!(
                cmd.get_arguments()
                    .find(|a| a.get_id() == "exlr8_manifest")
                    .and_then(|a| a.get_env())
                    .and_then(|s| s.to_str()),
                Some("EXLR8_MANIFEST"),
                "{sub} must bind EXLR8_MANIFEST"
            );
        }

        // 2. Runtime env parity in an isolated child process (never mutating parent env across parallel tests).
        const CHILD_SNAP: &str = "CUTEAFD_FAMILY_ENV_PARITY_CHILD_SNAP";
        if let Ok(snap) = std::env::var(CHILD_SNAP) {
            // `family::resolve` without `--exlr8-manifest` picks up EXLR8_MANIFEST=k1p5 from env.
            let resolved = resolve(Kind::Serve, args(None, &["--snapshot", &snap]))?
                .expect("resolved via EXLR8_MANIFEST env");
            assert_eq!(resolved.argv, ["cuteafd", "serve-kimi", "--snapshot", &snap]);
            assert_eq!(
                resolved.view.as_ref().and_then(|v| v.exlr8_v4_manifest()).map(|m| m.name.as_str()),
                Some("k1p5")
            );
            // Reparsing the dispatched `serve-kimi` command picks up the identical env manifest,
            // and `select_command_attention` accepts the pre-selected view without disagreement.
            let mut argv = resolved.argv;
            argv.extend(["--native-lib".into(), "/lib.so".into()]);
            let mut command = crate::cli::Cli::try_parse_from(&argv)?.command;
            crate::select_command_attention(&mut command, resolved.view)?;
            let crate::cli::Commands::ServeKimi(serve_args) = &command else {
                panic!("expected ServeKimi");
            };
            assert_eq!(serve_args.exlr8_manifest.as_deref(), Some("k1p5"));
            assert!(serve_args.attention.selected_view.as_ref().is_some_and(|v| v.is_native_exlr8_v4()));

            // `plan` parses the identical EXLR8_MANIFEST env value.
            let plan_cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", &snap])?;
            let crate::cli::Commands::Plan(plan_args) = plan_cli.command else {
                panic!("expected Plan");
            };
            assert_eq!(plan_args.exlr8_manifest.as_deref(), Some("k1p5"));

            // Explicit CLI `--exlr8-manifest` overrides env (and invalid override fails closed).
            let err = resolve(Kind::Serve, args(None, &["--snapshot", &snap, "--exlr8-manifest", "other"]))
                .err()
                .expect("explicit CLI override must take precedence over env");
            assert!(err.to_string().contains("other"), "{err:#}");
            return Ok(());
        }

        let dir = tempfile::tempdir()?;
        crate::test_support::seed_synthetic_kimi_exlr8_v4(dir.path())?;
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "commands::family::tests::exlr8_manifest_env_parity_across_family_detection_serve_golden_and_plan",
                "--nocapture",
            ])
            .env(CHILD_SNAP, dir.path())
            .env("EXLR8_MANIFEST", "k1p5")
            .output()?;
        anyhow::ensure!(
            output.status.success(),
            "env parity child failed: {}\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }
}
