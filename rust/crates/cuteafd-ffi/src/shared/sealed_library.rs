//! Native code authenticated by content before it is mapped. The candidate is
//! copied once into a private memfd, sealed immutable, hashed, and compared to
//! a digest from trusted provenance; only then is `/proc/self/fd/N` loaded.
//! The source path never reaches the dynamic loader and is never reopened, so
//! static queries and execution run on exactly the authenticated bytes.
use anyhow::{ensure, Context, Result};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::{fs::File, io::{self, Seek, SeekFrom}, os::fd::{AsRawFd, FromRawFd}, path::Path};

const SEALS: libc::c_int = libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

/// One dlopen'd image and the sealed file it was mapped from.
pub struct SealedLibrary {
    // Declaration order is drop order: unmap the image, then close the file.
    library: Library,
    file: File,
    sha256: String,
}

impl SealedLibrary {
    /// # Safety
    /// `expected_sha256` must come from trusted release provenance. The digest
    /// authenticates this file, not its dynamic dependencies; the caller
    /// trusts the code and the loader environment. Loading runs constructors.
    pub unsafe fn open(path: &Path, expected_sha256: &str) -> Result<Self> {
        let file = sealed_snapshot(path, expected_sha256)
            .with_context(|| format!("authenticate {}", path.display()))?;
        // SAFETY: the sealed file is held for the Library's lifetime and its
        // bytes were checked against the trusted digest above; the caller
        // trusts the authenticated code and its dependencies.
        let library = unsafe { Library::new(format!("/proc/self/fd/{}", file.as_raw_fd())) }
            .with_context(|| format!("load sealed {}", path.display()))?;
        Ok(Self { library, file, sha256: expected_sha256.to_owned() })
    }

    pub fn library(&self) -> &Library {
        &self.library
    }

    /// The sealed bytes the image was mapped from (read-only by seal).
    pub fn file(&self) -> &File {
        &self.file
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

impl std::fmt::Debug for SealedLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SealedLibrary").field("sha256", &self.sha256).finish_non_exhaustive()
    }
}

/// The image a native module's function pointers and context come from.
/// Path loads keep their historical behavior for families without kits.
pub(crate) enum ModuleLibrary {
    Path(Library),
    Sealed(SealedLibrary),
}

impl ModuleLibrary {
    pub(crate) fn get(&self) -> &Library {
        match self {
            Self::Path(library) => library,
            Self::Sealed(sealed) => sealed.library(),
        }
    }
}

/// Copy `path` once to a private memfd, seal it permanently immutable, then
/// hash exactly the bytes a later dlopen maps.
fn sealed_snapshot(path: &Path, expected_sha256: &str) -> Result<File> {
    ensure!(expected_sha256.len() == 64 && expected_sha256.bytes().all(|b|
        b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "invalid trusted library SHA256");
    let mut source = File::open(path).context("open native library candidate")?;
    ensure!(source.metadata()?.is_file(), "native library must be a regular file");
    // SAFETY: NUL-terminated static name; flags create a unique private fd.
    let fd = unsafe { libc::memfd_create(c"cuteafd-sealed-library".as_ptr(),
        libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
    if fd < 0 { return Err(io::Error::last_os_error()).context("create sealed library snapshot"); }
    // SAFETY: memfd_create returned a new owned descriptor, closed by File.
    let mut snapshot = unsafe { File::from_raw_fd(fd) };
    ensure!(io::copy(&mut source, &mut snapshot)? > 0, "empty native library snapshot");
    drop(source);
    // SAFETY: live private fd; F_ADD_SEALS takes an integer bitmask.
    if unsafe { libc::fcntl(snapshot.as_raw_fd(), libc::F_ADD_SEALS, SEALS) } < 0 {
        return Err(io::Error::last_os_error()).context("seal native library snapshot");
    }
    snapshot.seek(SeekFrom::Start(0))?;
    let mut sha = Sha256::new();
    io::copy(&mut snapshot, &mut sha)?;
    ensure!(format!("{:x}", sha.finalize()) == expected_sha256, "sealed library SHA256 mismatch");
    Ok(snapshot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    // Non-executable byte fixtures only: nothing here reaches dlopen.
    #[test]
    fn snapshot_is_sealed_and_holds_exactly_the_authenticated_bytes() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("byte-fixture");
        let bytes = b"non-executable library bytes";
        std::fs::write(&path, bytes).unwrap();
        let expected = format!("{:x}", Sha256::digest(bytes));
        let mut owned = sealed_snapshot(&path, &expected).unwrap();
        // SAFETY: live private fd and F_GET_SEALS has no additional argument.
        assert_eq!(unsafe { libc::fcntl(owned.as_raw_fd(), libc::F_GET_SEALS) } & SEALS, SEALS);
        // Rewriting the source after sealing cannot change the snapshot.
        std::fs::write(&path, b"substituted bytes").unwrap();
        owned.seek(SeekFrom::Start(0)).unwrap();
        let mut got = Vec::new();
        owned.read_to_end(&mut got).unwrap();
        assert_eq!(got, bytes);
        assert!(owned.write_all(b"x").is_err());
        assert!(owned.set_len(0).is_err());
        assert!(owned.set_len(4096).is_err());
    }

    #[test]
    fn digest_mismatch_is_refused_before_any_dlopen() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("byte-fixture");
        std::fs::write(&path, b"not an ELF image").unwrap();
        for digest in ["0".repeat(64), "A".repeat(64), "0".repeat(63), String::new()] {
            // SAFETY: refused before loading; the fixture never reaches dlopen.
            let error = unsafe { SealedLibrary::open(&path, &digest) }.unwrap_err();
            let chain = format!("{error:#}");
            assert!(chain.contains("SHA256") && !chain.contains("load sealed"), "{chain}");
        }
        std::fs::write(root.path().join("empty"), b"").unwrap();
        assert!(sealed_snapshot(&root.path().join("empty"), &format!("{:x}", Sha256::digest(b""))).is_err());
        assert!(sealed_snapshot(root.path(), &"0".repeat(64)).is_err());
    }
}
