//! CLI entry point for `cuteafd bench-remote-arena`: production RemoteArena M2a-HW G0
//! diagnosis & decisive-cell harness (RFC #425 R2 §§6–7).

use crate::cli::BenchRemoteArenaArgs;
use anyhow::{bail, Context, Result};
use cuteafd_transport::remote_arena::g0::runner::{
    run_g0_client, run_g0_server, G0ClientConfig, G0ServerConfig, MockSimulationOptions,
};
use cuteafd_transport::remote_arena::g0::{write_limit_label, G0MatrixConfig, G0Suite};
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Duration;

fn parse_usize_csv(spec: &str, label: &str) -> Result<Vec<usize>> {
    let values: Vec<usize> = spec
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|tok| {
            tok.parse::<usize>()
                .with_context(|| format!("invalid {label} value `{tok}`"))
        })
        .collect::<Result<Vec<_>>>()?;
    anyhow::ensure!(!values.is_empty(), "{label} list must not be empty");
    Ok(values)
}

fn parse_write_limits_csv(spec: &str) -> Result<Vec<Option<usize>>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let lower = tok.to_ascii_lowercase();
        let val = match lower.as_str() {
            "none" | "unbounded" | "inf" => None,
            s if s.ends_with("mib") => {
                let n: usize = s[..s.len() - 3]
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid write limit `{tok}`"))?;
                Some(
                    n.checked_mul(1024 * 1024)
                        .context("write limit MiB overflow")?,
                )
            }
            s if s.ends_with("kib") => {
                let n: usize = s[..s.len() - 3]
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid write limit `{tok}`"))?;
                Some(n.checked_mul(1024).context("write limit KiB overflow")?)
            }
            _ => Some(
                tok.parse::<usize>()
                    .with_context(|| format!("invalid write limit `{tok}`"))?,
            ),
        };
        if !seen.insert(val) {
            bail!(
                "duplicate entry `{}` (token `{tok}`) in --write-limits; each cap must be unique",
                write_limit_label(val)
            );
        }
        out.push(val);
    }
    anyhow::ensure!(!out.is_empty(), "write-limits list must not be empty");
    Ok(out)
}

pub(crate) fn run_bench_remote_arena(args: BenchRemoteArenaArgs) -> Result<()> {
    let timeout = Duration::from_millis(args.timeout_ms);
    let auth_token = args.auth_token.filter(|tok| !tok.is_empty());
    match args.mode.as_str() {
        "server" => {
            if args.mock {
                bail!(
                    "--mode server cannot be combined with --mock \
                     (CPU mock mode runs self-contained under --mode client --mock)"
                );
            }
            let native_lib = args
                .native_lib
                .clone()
                .or_else(|| std::env::var_os("CUTEAFD_NATIVE_LIB").map(PathBuf::from))
                .context("server mode requires --native-lib or CUTEAFD_NATIVE_LIB")?;
            let cfg = G0ServerConfig {
                listen: args.listen,
                rank: args.rank,
                arena_bytes: args.arena_bytes,
                qps: args.qps,
                native_lib,
                rdma_device: args.rdma_device,
                rdma_port: args.rdma_port,
                gid_index: args.gid_index,
                sysfs_root: args.sysfs_root,
                timeout,
                auth_token,
            };
            run_g0_server(cfg).context("running RemoteArena G0 Spark responder server")?;
            Ok(())
        }
        "client" => {
            let suites = G0Suite::parse_list(&args.suites)?;
            let engram_batches = parse_usize_csv(&args.engram_batches, "engram-batches")?;
            let kv_sizes = parse_usize_csv(&args.kv_sizes, "kv-sizes")?;
            let rank_counts = parse_usize_csv(&args.rank_counts, "rank-counts")?;
            let write_inflight_limits = parse_write_limits_csv(&args.write_limits)?;
            let peers = args
                .peers
                .as_deref()
                .map(|raw| {
                    raw.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            if !args.mock && peers.is_empty() {
                bail!("client mode without --mock requires --peers HOST:PORT,...");
            }
            let cfg = G0ClientConfig {
                peers,
                matrix: G0MatrixConfig {
                    suites,
                    qps_per_rank: args.qps,
                    window_per_qp: args.window,
                    warmup_trials: args.warmup,
                    timed_trials: args.repeats,
                    engram_batches,
                    kv_sizes,
                    kv_batch: args.kv_batch,
                    rank_counts,
                    write_inflight_limits,
                },
                cuda_device: args.cuda_device,
                native_lib: args.native_lib,
                rdma_device: args.rdma_device,
                rdma_port: args.rdma_port,
                gid_index: args.gid_index,
                sysfs_root: args.sysfs_root,
                output_dir: args.output_dir.clone(),
                timeout,
                skip_gpu_probe: args.skip_gpu_probe,
                auth_token,
                mock: args.mock,
                mock_ranks: args.mock_ranks,
                mock_arena_bytes: args.mock_arena_bytes,
                mock_options: MockSimulationOptions::default(),
            };
            let results =
                run_g0_client(&cfg).context("running RemoteArena G0 RTX initiator client")?;
            let summary = serde_json::json!({
                "mode": results.metadata.mode,
                "output_dir": args.output_dir,
                "results_json": args.output_dir.join("results.json"),
                "report_md": args.output_dir.join("REPORT.md"),
                "overall_verdict": results.overall_verdict,
            });
            println!("{}", serde_json::to_string_pretty(&summary)?);
            if !results.overall_verdict.passed {
                bail!(
                    "RemoteArena G0 harness failed verdict: {:?}",
                    results.overall_verdict.notes
                );
            }
            Ok(())
        }
        other => bail!("unsupported bench-remote-arena --mode `{other}` (expected server or client)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Commands};
    use clap::Parser;

    #[test]
    fn parses_write_limit_specifications() {
        let parsed = parse_write_limits_csv("1048576,2097152,unbounded").unwrap();
        assert_eq!(parsed, vec![Some(1_048_576), Some(2_097_152), None]);
        let human = parse_write_limits_csv("1MiB, 2MiB, none").unwrap();
        assert_eq!(human, vec![Some(1_048_576), Some(2_097_152), None]);
        assert!(parse_write_limits_csv("").is_err());
        assert!(parse_write_limits_csv("invalid").is_err());
        let dup_err = parse_write_limits_csv("1MiB,1048576").unwrap_err();
        assert!(dup_err.to_string().contains("duplicate entry `1_mib`"));
        let dup_unb = parse_write_limits_csv("unbounded,none").unwrap_err();
        assert!(dup_unb.to_string().contains("duplicate entry `unbounded`"));
    }

    #[test]
    fn server_defaults_to_loopback_and_rejects_mock_before_native_lib() {
        let default_srv = Cli::try_parse_from([
            "cuteafd",
            "bench-remote-arena",
            "--mode",
            "server",
        ])
        .unwrap();
        let Commands::BenchRemoteArena(def_args) = default_srv.command else {
            panic!("expected BenchRemoteArena");
        };
        assert_eq!(def_args.listen, "127.0.0.1:18760");

        // `--bind` alias is accepted as well as `--listen`.
        let bind_srv = Cli::try_parse_from([
            "cuteafd",
            "bench-remote-arena",
            "--mode",
            "server",
            "--bind",
            "10.55.0.1:18760",
            "--auth-token",
            "tok-123",
        ])
        .unwrap();
        let Commands::BenchRemoteArena(bind_args) = bind_srv.command else {
            panic!("expected BenchRemoteArena");
        };
        assert_eq!(bind_args.listen, "10.55.0.1:18760");
        assert_eq!(bind_args.auth_token.as_deref(), Some("tok-123"));

        // `--mode server --mock` fails closed BEFORE resolving native library or touching RDMA.
        let mock_srv = Cli::try_parse_from([
            "cuteafd",
            "bench-remote-arena",
            "--mode",
            "server",
            "--mock",
        ])
        .unwrap();
        let Commands::BenchRemoteArena(mock_args) = mock_srv.command else {
            panic!("expected BenchRemoteArena");
        };
        let err = run_bench_remote_arena(mock_args).unwrap_err();
        assert!(
            err.to_string().contains("--mode server cannot be combined with --mock"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn cli_parses_bench_remote_arena_server_and_client_modes() {
        let srv = Cli::try_parse_from([
            "cuteafd",
            "bench-remote-arena",
            "--mode",
            "server",
            "--listen",
            "10.55.0.1:18760",
            "--rank",
            "0",
            "--arena-bytes",
            "33822867456",
            "--native-lib",
            "/opt/cuteafd/lib/libcuteafd_native.so",
        ])
        .unwrap();
        let Commands::BenchRemoteArena(s_args) = srv.command else {
            panic!("expected BenchRemoteArena");
        };
        assert_eq!(s_args.mode, "server");
        assert_eq!(s_args.rank, 0);
        assert_eq!(s_args.arena_bytes, 33_822_867_456);

        let cli = Cli::try_parse_from([
            "cuteafd",
            "bench-remote-arena",
            "--mode",
            "client",
            "--mock",
            "--mock-ranks",
            "6",
            "--suites",
            "all",
            "--cuda-device",
            "0",
            "--write-limits",
            "1048576,2097152,unbounded",
            "--output-dir",
            "/tmp/g0-test",
        ])
        .unwrap();
        let Commands::BenchRemoteArena(c_args) = cli.command else {
            panic!("expected BenchRemoteArena");
        };
        assert_eq!(c_args.mode, "client");
        assert!(c_args.mock);
        assert_eq!(c_args.mock_ranks, 6);
        assert_eq!(c_args.cuda_device, 0);
        assert_eq!(c_args.qps, 4);
        assert_eq!(c_args.window, 256);
    }
}
