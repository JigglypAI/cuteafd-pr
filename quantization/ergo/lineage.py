"""Fail-closed orchestration-upgrade continuation lineage for Ergo MC production runs.

Old receipts, stage manifests, writer states, transfer ACKs, and ``identity.json``
are never rewritten or forged. An authorized orchestration upgrade appends an
immutable transition to ``lineage.json`` bound to the exact prior attempt, its
verified diagnosis, and unchanged numerical/source/corpus/recipe invariants.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import mc_package as mc
from ernie55_flash.identity import check_diagnosis, digest
from hy4_flash.storage import Stages
from inkling2.publish import regular
from kimi_k3.uniform_k2.storage import atomic_json, canonical, sha256_file, verify_receipt
from . import down_qualification, recipe


SCHEMA = "ergo-orchestration-lineage-v1"
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX40 = re.compile(r"[0-9a-f]{40}")
LINEAGE_WRITER_RE = re.compile(r"^(?P<label>.+)\.lineage-(?P<short>[0-9a-f]{12})$")

UPGRADEABLE_IDENTITY_KEYS = frozenset((
    "code",
    "gptqmodel",
    "extension",
    "down_qualification_sha256",
))

REQUIRED_FIXED_KEYS = (
    "source_repo",
    "source_revision",
    "corpus_sha256",
    "seed",
    "sigma_reg",
    "codebook",
    "codebook_multiplier",
    "down_objective",
    "upstream_activations",
    "core_bits",
    "expert_bits",
)

# Core numerical, model-forward, corpus, routing, and Hessian files that must
# remain byte-identical across an orchestration-only continuation.
IMMUTABLE_NUMERICAL_FILES = frozenset((
    "quantization/ergo/recipe.py",
    "quantization/ergo/forward.py",
    "quantization/ergo/preflight.py",
    "quantization/ergo/routing.py",
    "quantization/ergo/hessian.py",
    "quantization/ergo/norm_objective.py",
    "quantization/ergo/prepare_corpus.py",
    "quantization/ergo/resplit.py",
    "quantization/panel_corpus.py",
    "quantization/inkling2/numerical.py",
    "quantization/hy4_flash/run.py",
    "quantization/hy4_flash/gates.py",
    "quantization/ernie55_flash/routing.py",
))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def writer_identity(identity: dict) -> dict:
    """Return the exact canonical DirectMCWriter identity dict for an Ergo producer identity."""
    if (identity.get("codebook", "mul1") != "mul1"
            or identity.get("codebook_multiplier", mc.MUL1) != mc.MUL1):
        raise ValueError("Ergo encodes require the pinned MUL1 codebook")
    frozen = dict(
        deepcopy(identity),
        codebook="mul1",
        codebook_multiplier=mc.MUL1,
        schema="cuteafd-core-package-v1",
        family="ergo",
        source_repo=recipe.SOURCE_REPO,
        source_revision=recipe.SOURCE_REVISION,
    )
    return json.loads(canonical(frozen))


def check_compatible_identities(parent: dict, child: dict) -> None:
    """Fail closed unless parent and child preserve every numerical, corpus, and recipe invariant."""
    if not isinstance(parent, dict) or not isinstance(child, dict):
        raise ValueError("orchestration lineage requires mapping identities")
    if digest(parent) == digest(child):
        raise ValueError("orchestration upgrade requires a distinct child identity")
    for key in REQUIRED_FIXED_KEYS:
        if key not in parent or key not in child:
            raise ValueError(f"orchestration lineage identity missing required invariant: {key}")
    if parent["source_repo"] != recipe.SOURCE_REPO or child["source_repo"] != recipe.SOURCE_REPO:
        raise ValueError("orchestration lineage source repository differs from pinned Ergo recipe")
    if parent["source_revision"] != recipe.SOURCE_REVISION or child["source_revision"] != recipe.SOURCE_REVISION:
        raise ValueError("orchestration lineage source revision differs from pinned Ergo recipe")
    if (parent["codebook"] != "mul1" or parent["codebook_multiplier"] != mc.MUL1
            or parent["core_bits"] != [8, 6] or parent["expert_bits"] != 4):
        raise ValueError("orchestration lineage codebook or bitwidth differs from pinned Ergo recipe")
    p_fixed = {k: v for k, v in parent.items() if k not in UPGRADEABLE_IDENTITY_KEYS}
    c_fixed = {k: v for k, v in child.items() if k not in UPGRADEABLE_IDENTITY_KEYS}
    if p_fixed != c_fixed:
        raise ValueError("orchestration upgrade cannot change source, corpus, recipe, bitwidths, or runtime")
    if "code" in parent or "code" in child:
        p_code, c_code = parent.get("code"), child.get("code")
        if not isinstance(p_code, dict) or not isinstance(c_code, dict):
            raise ValueError("orchestration lineage code inventory must be a mapping")
        for path in sorted(IMMUTABLE_NUMERICAL_FILES):
            if path in p_code or path in c_code:
                old_sha, new_sha = p_code.get(path), c_code.get(path)
                if not isinstance(old_sha, str) or not HEX64.fullmatch(old_sha) or old_sha != new_sha:
                    raise ValueError(f"orchestration upgrade cannot modify immutable numerical file: {path}")
    if "extension" in parent or "extension" in child:
        p_ext, c_ext = parent.get("extension"), child.get("extension")
        if not isinstance(p_ext, dict) or not isinstance(c_ext, dict):
            raise ValueError("orchestration lineage extension receipt must be a mapping")
        for field in ("torch", "cuda", "architecture"):
            if p_ext.get(field) != c_ext.get(field):
                raise ValueError(f"orchestration upgrade cannot change extension {field}")
        if c_ext.get("architecture") != "12.0":
            raise ValueError("orchestration upgrade requires SM120 extension architecture")
    if "gptqmodel" in parent or "gptqmodel" in child:
        p_fork, c_fork = parent.get("gptqmodel"), child.get("gptqmodel")
        if not isinstance(p_fork, dict) or not isinstance(c_fork, dict):
            raise ValueError("orchestration lineage fork provenance must be a mapping")
        if p_fork.get("repository") != c_fork.get("repository"):
            raise ValueError("orchestration upgrade cannot change GPTQModel repository")
        rev = c_fork.get("revision")
        if not isinstance(rev, str) or not HEX40.fullmatch(rev) or rev == down_qualification.OLD_FORK:
            raise ValueError("orchestration upgrade requires a valid fixed GPTQModel revision")


@dataclass(frozen=True)
class RunLineage:
    root_key: str
    active_key: str
    identities: dict[str, dict]
    transitions: tuple[dict, ...]
    raw: dict

    @property
    def root_identity(self) -> dict:
        return self.identities[self.root_key]

    @property
    def active_identity(self) -> dict:
        return self.identities[self.active_key]

    @property
    def ordered_keys(self) -> tuple[str, ...]:
        return (self.root_key, *(t["child_identity_sha256"] for t in self.transitions))

    @property
    def accepted_keys(self) -> frozenset[str]:
        return frozenset(self.ordered_keys)

    @property
    def predecessor_keys(self) -> frozenset[str]:
        return self.accepted_keys - {self.active_key}

    @property
    def writer_identity_list(self) -> list[dict]:
        return [writer_identity(self.identities[k]) for k in self.ordered_keys]

    @property
    def writer_identities_by_digest(self) -> dict[str, dict]:
        result = {}
        for k in self.ordered_keys:
            wid = writer_identity(self.identities[k])
            result[digest(wid)] = wid
        return result


def load_lineage(root: Path) -> RunLineage | None:
    """Load and strictly verify ``root/lineage.json`` against ``root/identity.json``."""
    root = Path(root)
    path = root / "lineage.json"
    if not path.exists():
        return None
    frozen_path = regular(root / "identity.json")
    lineage_path = regular(path)
    root_identity = json.loads(frozen_path.read_bytes())
    root_key = digest(root_identity)
    data = json.loads(lineage_path.read_bytes())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("invalid Ergo orchestration lineage schema")
    if data.get("root_identity_sha256") != root_key:
        raise ValueError("lineage root identity differs from frozen identity.json")
    identities = data.get("identities")
    if not isinstance(identities, dict) or root_key not in identities:
        raise ValueError("lineage missing frozen root identity")
    if identities[root_key] != root_identity:
        raise ValueError("lineage root identity body differs from frozen identity.json")
    for k, ident in identities.items():
        if not isinstance(k, str) or not HEX64.fullmatch(k) or not isinstance(ident, dict) or digest(ident) != k:
            raise ValueError("corrupted identity entry in lineage.json")
    transitions = data.get("transitions")
    if not isinstance(transitions, list) or not transitions:
        raise ValueError("lineage.json must contain at least one transition")
    prev_key = root_key
    seen = {root_key}
    for tr in transitions:
        if not isinstance(tr, dict):
            raise ValueError("invalid lineage transition record")
        parent_key = tr.get("parent_identity_sha256")
        child_key = tr.get("child_identity_sha256")
        if parent_key != prev_key:
            raise ValueError("discontinuous orchestration lineage transition chain")
        if not isinstance(child_key, str) or child_key not in identities or child_key in seen:
            raise ValueError("unknown or cyclic child identity in lineage.json")
        check_compatible_identities(identities[parent_key], identities[child_key])
        failure_sha = tr.get("failure_sha256")
        diag_sha = tr.get("diagnosis_sha256")
        diag = tr.get("diagnosis")
        if (not isinstance(failure_sha, str) or not HEX64.fullmatch(failure_sha)
                or not isinstance(diag_sha, str) or not HEX64.fullmatch(diag_sha)
                or not isinstance(diag, dict)):
            raise ValueError("lineage transition missing failure or diagnosis provenance")
        if (diag.get("identity_sha256") != parent_key
                or diag.get("failure_sha256") != failure_sha
                or not all(isinstance(diag.get(f), str) and diag[f].strip() for f in ("cause", "resolution"))):
            raise ValueError("lineage transition diagnosis does not bind parent failure")
        target = diag.get("target_identity_sha256")
        if target is not None and target != child_key:
            raise ValueError("lineage transition diagnosis target differs from child identity")
        if not isinstance(tr.get("reason"), str) or not tr["reason"].strip():
            raise ValueError("lineage transition missing reason")
        if not isinstance(tr.get("recorded_at"), str) or not tr["recorded_at"].strip():
            raise ValueError("lineage transition missing timestamp")
        for head_field in ("parent_head", "child_head"):
            head = tr.get(head_field)
            if head is not None and (not isinstance(head, str) or not HEX40.fullmatch(head)):
                raise ValueError(f"invalid {head_field} in lineage.json")
        seen.add(child_key)
        prev_key = child_key
    if set(identities) != seen:
        raise ValueError("unreferenced identity present in lineage.json")
    if data.get("active_identity_sha256") != prev_key:
        raise ValueError("lineage active_identity_sha256 differs from chain tail")
    return RunLineage(
        root_key=root_key,
        active_key=prev_key,
        identities=identities,
        transitions=tuple(transitions),
        raw=data,
    )


def active_identity_for_root(root: Path) -> tuple[dict, str, RunLineage | None]:
    """Return ``(active_identity, active_key, lineage_or_None)`` for a production root."""
    root = Path(root)
    lineage = load_lineage(root)
    if lineage is not None:
        return lineage.active_identity, lineage.active_key, lineage
    ident = json.loads(regular(root / "identity.json").read_bytes())
    return ident, digest(ident), None


def record_transition(
    root: Path,
    *,
    parent_identity: dict,
    child_identity: dict,
    prior_attempt: dict,
    diagnosis_path: Path,
    diagnosis: dict,
    parent_head: str | None = None,
    child_head: str | None = None,
) -> RunLineage:
    """Validate and atomically record an orchestration-upgrade transition in ``root/lineage.json``."""
    root = Path(root)
    parent_key = digest(parent_identity)
    child_key = digest(child_identity)
    check_compatible_identities(parent_identity, child_identity)
    check_diagnosis(prior_attempt, diagnosis, parent_key)
    target = diagnosis.get("target_identity_sha256")
    if target is not None and target != child_key:
        raise ValueError("diagnosis target_identity_sha256 differs from upgraded producer identity")
    existing = load_lineage(root)
    if existing is None:
        frozen = json.loads(regular(root / "identity.json").read_bytes())
        if digest(frozen) != parent_key or frozen != parent_identity:
            raise ValueError("parent identity differs from frozen identity.json")
        identities = {parent_key: deepcopy(parent_identity)}
        transitions = []
        root_key = parent_key
    else:
        if existing.active_key != parent_key or existing.active_identity != parent_identity:
            raise ValueError("parent identity differs from active lineage head")
        identities = deepcopy(existing.identities)
        transitions = deepcopy(list(existing.transitions))
        root_key = existing.root_key
    if child_key in identities:
        raise ValueError("refusing cyclic orchestration upgrade to an already-recorded identity")
    reason = diagnosis.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        reason = f"{diagnosis['cause'].strip()} -> {diagnosis['resolution'].strip()}"
    transition = dict(
        parent_identity_sha256=parent_key,
        parent_head=parent_head,
        child_identity_sha256=child_key,
        child_head=child_head,
        failure_sha256=digest(prior_attempt),
        diagnosis_sha256=sha256_file(diagnosis_path),
        diagnosis=deepcopy(diagnosis),
        reason=reason,
        recorded_at=_now_iso(),
    )
    identities[child_key] = deepcopy(child_identity)
    transitions.append(transition)
    document = dict(
        schema=SCHEMA,
        root_identity_sha256=root_key,
        active_identity_sha256=child_key,
        identities=identities,
        transitions=transitions,
    )
    atomic_json(root / "lineage.json", document)
    return load_lineage(root)


def _find_qualified_ancestor(
    identities: list[dict],
    *,
    expected_sha: str,
    receipt_code_sha: str,
    current_code: dict,
    current_fork: dict,
    current_extension: dict,
) -> dict:
    """Locate the attested ancestor identity whose exact code/fork/extension produced the receipt."""
    for candidate in reversed(identities):
        if candidate.get("down_qualification_sha256") != expected_sha:
            continue
        if candidate.get("gptqmodel") != current_fork or candidate.get("extension") != current_extension:
            continue
        cand_code = candidate.get("code")
        if not isinstance(cand_code, dict):
            continue
        if down_qualification.digest(cand_code) != receipt_code_sha:
            continue
        for path in sorted(IMMUTABLE_NUMERICAL_FILES):
            if path in cand_code or path in current_code:
                if cand_code.get(path) != current_code.get(path):
                    raise ValueError(
                        f"immutable numerical file {path} changed; re-run ergo.down_qualification"
                    )
        return candidate
    raise ValueError(
        "down qualification receipt does not bind upgraded code/fork/extension; "
        "re-run ergo.down_qualification"
    )


def validate_orchestration_upgrade_qualification(
    *,
    root: Path,
    resume_from_identity: str | None,
    receipt_path: Path,
    expected_sha: str,
    current_bound: dict,
    current_code: dict,
    current_fork: dict,
    current_extension: dict,
    norm_eps: float,
) -> str:
    """Allow reusing an attested ancestor's down-qualification receipt ONLY on orchestration-only upgrades.

    Supports both the initial ``--resume-from-identity`` transition and subsequent
    same-identity resumes of an already-recorded ``lineage.json``. If the GPTQModel
    fork, compiled extension, or any immutable numerical file changed, callers must
    provide a fresh down-qualification receipt bound to the upgraded code/binary.
    """
    root = Path(root)
    parent_identity, parent_key, existing_lineage = active_identity_for_root(root)
    if resume_from_identity is not None:
        if not isinstance(resume_from_identity, str) or not HEX64.fullmatch(resume_from_identity):
            raise ValueError("invalid --resume-from-identity digest")
        if parent_key != resume_from_identity:
            raise ValueError("requested --resume-from-identity differs from the active recorded identity")
        if expected_sha != parent_identity.get("down_qualification_sha256"):
            raise ValueError("down qualification receipt differs from both current binding and parent run")
        chain = (
            [existing_lineage.identities[k] for k in existing_lineage.ordered_keys]
            if existing_lineage is not None
            else [parent_identity]
        )
    else:
        if existing_lineage is None:
            raise ValueError("down qualification receipt differs from current binding")
        if (parent_identity.get("code") != current_code
                or parent_identity.get("gptqmodel") != current_fork
                or parent_identity.get("extension") != current_extension
                or parent_identity.get("down_qualification_sha256") != expected_sha):
            raise ValueError("current checkout differs from active lineage identity")
        chain = [existing_lineage.identities[k] for k in existing_lineage.ordered_keys]
    if current_fork != parent_identity.get("gptqmodel") or current_extension != parent_identity.get("extension"):
        raise ValueError(
            "down qualification receipt does not bind upgraded GPTQModel fork/extension; "
            "re-run ergo.down_qualification"
        )
    receipt = down_qualification.sealed_json(receipt_path, expected_sha)
    receipt_binding = receipt.get("binding")
    if not isinstance(receipt_binding, dict):
        raise ValueError("parent down qualification receipt missing binding")
    parent_rev = receipt_binding.get("producer_revision")
    parent_ext_sha = receipt_binding.get("extension_receipt_sha256")
    receipt_code_sha = receipt_binding.get("code_sha256")
    if (not isinstance(parent_rev, str) or not HEX40.fullmatch(parent_rev)
            or not isinstance(parent_ext_sha, str) or not HEX64.fullmatch(parent_ext_sha)
            or not isinstance(receipt_code_sha, str) or not HEX64.fullmatch(receipt_code_sha)):
        raise ValueError("parent down qualification receipt has invalid revision, code, or extension digest")
    ancestor = _find_qualified_ancestor(
        chain,
        expected_sha=expected_sha,
        receipt_code_sha=receipt_code_sha,
        current_code=current_code,
        current_fork=current_fork,
        current_extension=current_extension,
    )
    parent_bound = dict(
        current_bound,
        producer_revision=parent_rev,
        code_sha256=down_qualification.digest(ancestor["code"]),
        fork=ancestor["gptqmodel"],
        extension=ancestor["extension"],
        extension_receipt_sha256=parent_ext_sha,
    )
    return down_qualification.validate_receipt(receipt_path, expected_sha, parent_bound, norm_eps=norm_eps)


def block_writer_dirs(writers_root: Path, label: str, *, allow_lineage: bool = True) -> list[Path]:
    """Return ordered existing writer directories for one block (``label`` plus ``label.lineage-*``)."""
    writers_root = Path(writers_root)
    primary = writers_root / label
    dirs = []
    if primary.exists():
        if primary.is_symlink() or not primary.is_dir():
            raise ValueError(f"invalid writer directory for {label}")
        dirs.append(primary)
    continuations = []
    if writers_root.exists():
        prefix = label + ".lineage-"
        for entry in sorted(writers_root.iterdir()):
            if entry.name.startswith(prefix):
                match = LINEAGE_WRITER_RE.fullmatch(entry.name)
                if not allow_lineage or match is None or match.group("label") != label:
                    raise ValueError(f"unexpected lineage writer directory: {entry.name}")
                if entry.is_symlink() or not entry.is_dir():
                    raise ValueError(f"invalid lineage writer directory: {entry.name}")
                continuations.append(entry)
    if continuations and not dirs:
        raise ValueError(f"lineage continuation writer exists without primary writer for {label}")
    dirs.extend(continuations)
    return dirs


class ErgoStages(Stages):
    """StageStore that writes under the active identity and checksum-verifies predecessor stages."""

    def __init__(self, root, identity, *, predecessor_identities=()):
        super().__init__(root, identity)
        self.predecessor_identities = frozenset(predecessor_identities) - {identity}
        self._verified_predecessors: set[str] = set()

    def load(self, name, *, checksum=False):
        directory = self.directory(name)
        path = directory / "manifest.json"
        if not path.exists():
            return None
        manifest = json.loads(path.read_text())
        stage_identity = manifest.get("identity")
        if stage_identity == self.identity:
            return super().load(name, checksum=checksum)
        if stage_identity not in self.predecessor_identities or manifest.get("stage") != name:
            raise ValueError("phase identity differs")
        self._validate_entries(manifest["entries"])
        must_hash = checksum or (name not in self._verified_predecessors)
        for entry in manifest["entries"]:
            target = directory / entry["filename"]
            if target.is_symlink():
                raise ValueError("refuse symlink phase payload")
            verify_receipt(target, entry, checksum=must_hash)
        if must_hash:
            self._verified_predecessors.add(name)
        self._manifests[name] = manifest
        return manifest
