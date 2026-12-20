//! Provenance for one live, full-panel scoring path. Never import an old dump.
use crate::fidelity::Run;
use crate::fidelity_cli::RunArgs;
use crate::reference::Window;
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::Path;

pub(crate) struct Capture {
    pub(super) job: u64,
    pub(super) command: Vec<String>,
    pub(super) windows: Vec<Value>,
}

impl Capture {
    pub(crate) fn begin(args: &RunArgs) -> Result<Option<Self>> {
        if !args.capture_manifest {
            return Ok(None);
        }
        ensure!(
            args.tier == "full" && args.reference.is_none() && args.rows.is_none(),
            "capture requires a published full panel"
        );
        let dir = args
            .dump_dir
            .as_ref()
            .context("capture requires --dump-dir")?;
        ensure!(!dir.is_symlink(), "capture dump directory cannot be a symlink");
        ensure!(
            dir.read_dir()?.next().is_none(),
            "capture requires an empty dump directory"
        );
        let out = std::path::absolute(&args.out)?;
        let parent = out
            .parent()
            .context("missing output parent")?
            .canonicalize()?;
        ensure!(
            !parent.starts_with(dir.canonicalize()?) && !out.is_symlink(),
            "place --out outside the captured dump directory"
        );
        ensure!(
            args.api_key.is_none() && !args.url.contains(['@', '?', '#']),
            "capture records argv, use --api-key-file and a credential-free URL"
        );
        let job = std::env::var("PEERSWARM_JOB_ID")
            .context("capture requires a durable job")?
            .parse()?;
        ensure!(job > 0, "invalid job ID");
        let command = std::env::args_os()
            .map(|s| s.into_string().ok().context("non-UTF8 argument"))
            .collect::<Result<_>>()?;
        Ok(Some(Self {
            job,
            command,
            windows: Vec::new(),
        }))
    }

    pub(crate) fn finish(self, root: &Path, run: &Run, vocab: usize, count: usize) -> Result<()> {
        ensure!(
            count > 0 && self.windows.len() == count && run.dataset.is_some() && run.tier == "full",
            "incomplete capture"
        );
        let revision = crate::fidelity::snapshot_revision(run)?;
        ensure!(
            run.settings["model"] == run.checkpoint,
            "served checkpoint mismatch"
        );
        ensure!(
            run.settings["snapshot"]
                .as_str()
                .and_then(crate::report::hub_repo)
                .as_deref()
                == Some(run.checkpoint.as_str()),
            "snapshot checkpoint mismatch"
        );
        let settings = run.settings["settings"]
            .as_array()
            .context("missing settings")?;
        let mut names = std::collections::BTreeSet::new();
        ensure!(
            !settings.is_empty()
                && settings.iter().all(|s| s["name"]
                    .as_str()
                    .is_some_and(|n| !n.is_empty() && names.insert(n))
                    && s.get("value").is_some()
                    && matches!(
                        s["source"].as_str(),
                        Some("default" | "resolved" | "env" | "cli")
                    )),
            "missing, duplicate or unresolved capture settings"
        );
        let manifest = json!({
            "schema":"cuteafd.fidelity.capture/1", "job_id":self.job, "command":self.command,
            "arm":run.arm, "checkpoint":run.checkpoint, "snapshot_revision":revision,
            "engine":run.engine, "server":run.settings, "dataset":run.dataset, "tier":run.tier,
            "reference_selection":run.reference_selection,
            "set_sha256":run.set_sha256, "reference_sha256":run.reference_sha256,
            "path_shape":run.path_shape, "verify_rows":run.verify_rows,
            "format":"safetensors/log_probs/f32le/1", "vocab":vocab, "windows":self.windows,
        });
        let mut file = tempfile::NamedTempFile::new_in(root)?;
        let bytes = serde_json::to_vec(&manifest)?;
        let digest = Sha256::digest(&bytes);
        file.write_all(&bytes)?;
        file.as_file().sync_all()?;
        file.persist_noclobber(root.join("capture.json"))?;
        eprintln!("fidelity capture job={} capture.json sha256={digest:x}", self.job);
        Ok(())
    }
}

pub(super) fn inventory(window: &Window, index: &[u8], rows: Vec<Value>) -> Result<Value> {
    ensure!(
        window.media.is_empty() && rows.len() == window.positions.len(),
        "capture requires complete text windows"
    );
    let end = window.positions.last().context("empty capture window")?.pos + 1;
    ensure!(
        end == window.tokens.len()
            && window
                .positions
                .iter()
                .map(|p| p.pos)
                .eq(window.score_from..end),
        "incomplete capture history"
    );
    // run_with has checked this exact token sequence against the live probe echo.
    let mut teacher = Sha256::new();
    for id in &window.tokens[..end] {
        teacher.update(id.to_le_bytes());
    }
    Ok(
        json!({"id":window.id, "score_from":window.score_from, "token_count":end,
        "teacher_u32le_sha256":format!("{:x}",teacher.finalize()),
        "index_bytes":index.len(), "index_sha256":format!("{:x}",Sha256::digest(index)), "rows":rows}),
    )
}
