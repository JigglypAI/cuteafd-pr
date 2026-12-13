//! The trusted identity of one file of a published HF snapshot: its blob id, accepted only
//! when the snapshot links into its own model's immutable blob store.
use anyhow::{ensure, Context, Result};
use std::{fs, path::Path};

fn is_sha256(id: &str) -> bool {
    id.len() == 64 && id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A store directory must be a real directory: a symlinked one would resolve a blob name in
/// some other place.
/// Known limit (agy #22800): a directory swapped for a link after this check is not caught.
fn store_dir(dir: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(dir).with_context(|| format!("store directory {}", dir.display()))?;
    ensure!(meta.is_dir(), "{} is not a real store directory", dir.display());
    Ok(())
}

/// Requires the normal HF snapshot symlink, pointing directly to a regular named blob inside
/// this model's immutable cache, and returns that blob id. Mutable local copies are refused,
/// and so is a symlinked store directory at or below the model repo or the shared store. The
/// hub root and its parents are the operator's configured location and may be links (every
/// host's `~/.cache/huggingface/hub` points at the SparkNest hub).
/// The contents are not rehashed: the id is the published LFS digest the store filed them under.
pub(crate) fn published_blob(repo: &Path, file: &Path) -> Result<String> {
    let link = fs::read_link(file).with_context(|| format!("a published blob link is required: {}", file.display()))?;
    let id = link.file_name().and_then(|v| v.to_str()).context("missing published blob digest")?;
    ensure!(link == Path::new("../../blobs").join(id), "snapshot link is not its own model's blob");
    let blobs = repo.join("blobs");
    store_dir(repo)?;
    store_dir(&blobs)?;
    let blob = blobs.join(id);
    let meta = fs::symlink_metadata(&blob).with_context(|| format!("published blob {}", blob.display()))?;
    if !meta.is_file() {
        // SparkNest deduplicates HF LFS names into hub/blobs/xx/content-id. The
        // logical blob identity stays the same; validate the exact relative shape
        // and forbid arbitrary symlink chains/local substitutions.
        ensure!(meta.file_type().is_symlink(), "published blob is not a file or SparkNest link");
        let shared = fs::read_link(&blob)?;
        let key = shared.file_name().and_then(|name| name.to_str()).context("missing SparkNest blob key")?;
        ensure!(is_sha256(key), "invalid SparkNest blob key");
        ensure!(shared == Path::new("../../blobs").join(&key[..2]).join(key),
            "blob link must stay in the shared content store");
        let shared_store = repo.parent().context("missing HF hub")?.join("blobs");
        let prefix = shared_store.join(&key[..2]);
        store_dir(&shared_store)?;
        store_dir(&prefix)?;
        let meta = fs::symlink_metadata(prefix.join(key))?;
        ensure!(meta.is_file() && meta.permissions().readonly(), "SparkNest backing must be a read-only file");
    }
    Ok(id.to_owned())
}

/// [`published_blob`] of `snapshot/name` for an LFS payload: the snapshot's revision,
/// `snapshots` and repo directories must be real directories (a redirected one would resolve
/// `../../blobs` in another store), and the id is the payload's sha256.
pub(crate) fn published_payload_sha256(snapshot: &Path, name: &str) -> Result<String> {
    ensure!(Path::new(name).components().count() == 1 && !name.starts_with('.'), "unsupported snapshot file name {name}");
    let snapshots = snapshot.parent().context("missing snapshots directory")?;
    let repo = snapshots.parent().context("missing model repo directory")?;
    ensure!(snapshots.file_name().is_some_and(|n| n == "snapshots"), "{} is not a published snapshot", snapshot.display());
    for dir in [repo, snapshots, snapshot] {
        store_dir(dir)?;
    }
    let id = published_blob(repo, &snapshot.join(name))?;
    ensure!(is_sha256(&id), "{name} links to {id}, not a sha256 blob");
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{symlink, PermissionsExt};

    /// Review #2656: each store directory redirected elsewhere is refused, although every link
    /// text and blob name below it is right. A symlinked hub root is the normal host layout.
    #[test]
    fn redirected_store_directories_are_refused_but_a_linked_hub_is_not() -> Result<()> {
        let root = tempfile::tempdir()?;
        let hub = root.path().join("store/hub");
        let repo = hub.join("models--a--b");
        let snapshot = repo.join("snapshots/rev");
        let (oid, key) = ("ab".repeat(32), "cd".repeat(32));
        fs::create_dir_all(&snapshot)?;
        fs::create_dir_all(repo.join("blobs"))?;
        fs::create_dir_all(hub.join("blobs/cd"))?;
        fs::write(hub.join("blobs/cd").join(&key), b"weights")?;
        fs::set_permissions(hub.join("blobs/cd").join(&key), fs::Permissions::from_mode(0o444))?;
        symlink(Path::new("../../blobs/cd").join(&key), repo.join("blobs").join(&oid))?;
        symlink(Path::new("../../blobs").join(&oid), snapshot.join("shard"))?;
        assert_eq!(published_payload_sha256(&snapshot, "shard")?, oid);

        let cache = root.path().join("cache-hub");
        symlink(&hub, &cache)?;
        let linked = cache.join("models--a--b/snapshots/rev");
        assert_eq!(published_payload_sha256(&linked, "shard")?, oid, "a symlinked hub root is the operator's choice");

        for dir in [repo.join("blobs"), hub.join("blobs/cd"), hub.join("blobs")] {
            let away = root.path().join("away");
            fs::rename(&dir, &away)?;
            symlink(&away, &dir)?;
            assert!(snapshot.join("shard").exists() || dir == repo.join("blobs"), "{} still resolves", dir.display());
            let error = published_payload_sha256(&snapshot, "shard").unwrap_err().to_string();
            assert!(error.contains("not a real store directory"), "{}: {error}", dir.display());
            fs::remove_file(&dir)?;
            fs::rename(&away, &dir)?;
            assert_eq!(published_payload_sha256(&snapshot, "shard")?, oid);
        }
        Ok(())
    }

    #[test]
    fn only_the_models_own_immutable_blob_is_an_identity() -> Result<()> {
        let hub = tempfile::tempdir()?;
        let repo = hub.path().join("models--a--b");
        let snapshot = repo.join("snapshots/rev");
        fs::create_dir_all(&snapshot)?;
        fs::create_dir_all(repo.join("blobs"))?;
        let (oid, key) = ("ab".repeat(32), "cd".repeat(32));
        let link = |name: &str, to: &Path| symlink(to, snapshot.join(name));
        let own = Path::new("../../blobs").join(&oid);

        // A native HF cache: the snapshot links to a regular blob.
        fs::write(repo.join("blobs").join(&oid), b"weights")?;
        link("native", &own)?;
        assert_eq!(published_payload_sha256(&snapshot, "native")?, oid);
        // A 64-hex name outside the model's blob store is not an identity (review #2651 finding 4).
        let elsewhere = hub.path().join(&oid);
        fs::write(&elsewhere, b"other weights")?;
        link("outside", &elsewhere)?;
        assert!(published_payload_sha256(&snapshot, "outside").is_err());
        // Neither is a plain file, a git blob id or a nested name.
        fs::write(snapshot.join("plain"), b"weights")?;
        assert!(published_payload_sha256(&snapshot, "plain").is_err());
        let git = "ab".repeat(20);
        fs::write(repo.join("blobs").join(&git), b"{}")?;
        link("git", &Path::new("../../blobs").join(&git))?;
        assert!(published_payload_sha256(&snapshot, "git").is_err());
        assert!(published_payload_sha256(&snapshot, "x/native").is_err());

        // SparkNest: the blob links into the shared store, whose backing must be read-only.
        fs::remove_file(repo.join("blobs").join(&oid))?;
        fs::create_dir_all(hub.path().join("blobs/cd"))?;
        let backing = hub.path().join("blobs/cd").join(&key);
        fs::write(&backing, b"weights")?;
        symlink(Path::new("../../blobs/cd").join(&key), repo.join("blobs").join(&oid))?;
        assert!(published_payload_sha256(&snapshot, "native").is_err(), "writable backing");
        fs::set_permissions(&backing, fs::Permissions::from_mode(0o444))?;
        assert_eq!(published_payload_sha256(&snapshot, "native")?, oid);
        // A blob link that leaves the shared store is refused.
        fs::remove_file(repo.join("blobs").join(&oid))?;
        symlink(&elsewhere, repo.join("blobs").join(&oid))?;
        assert!(published_payload_sha256(&snapshot, "native").is_err());
        // So is a redirected revision directory.
        symlink(&snapshot, repo.join("snapshots/alias"))?;
        assert!(published_payload_sha256(&repo.join("snapshots/alias"), "native").is_err());
        Ok(())
    }
}
