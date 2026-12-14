"""Package and Hub repository names (TJ #18966, 2026-12-11).

The codebook takes the place of the old ``EXL3`` token: ``<Model>-<CODEBOOK>-K<bits>-MC`` for an MC
package and ``<Model>-<CODEBOOK>-K<bits>`` for a plain one, for example
``Qwen4-35B-A3B-MCG-K4-MC``; a non-integer width is spelled with ``P`` (``-FITQp-K2P5-MC``). The ``fitq``
codebook is FITQp, spelled ``FITQp`` (TJ, CuteAFD #797): ``Qwen4-35B-A3B-FITQp-K3-MC``.
``<Model>`` is the source repository's name without a ``-BF16`` suffix. A research package whose routed gate / up
projections store per-expert input scales (``expert_fc1_scales = "per-expert"``, #797) adds ``-PerExpertGU``
after the width: ``Qwen4-35B-A3B-FITQp-K2-PerExpertGU-MC``. A package whose scales were refitted to its codes
(#780, a pass with ``refit_scales``) then adds ``-REFIT``: ``Qwen4-35B-A3B-FITQp-K2-REFIT-MC``.
The same name is the package directory under the recipe's ``output`` and the repository under
``ORGANIZATION``.
"""
from __future__ import annotations

import re

ORGANIZATION = "wrldsuksgo2mars"
_PRECISION = re.compile(r"-bf16$", re.IGNORECASE)
_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_TOKENS = {"fitq": "FITQp"}   # a codebook's name token where it is not the upper-cased codebook


def model_name(source_repo):
    """``ORG/Name-BF16`` -> ``Name``."""
    name = _PRECISION.sub("", str(source_repo).rsplit("/", 1)[-1])
    if not _SAFE.fullmatch(name):
        raise ValueError(f"cannot name a package after source repository {source_repo!r}")
    return name


def is_width(bits):
    """A routed-expert width: a positive integer, or a non-integer rate whose 16x16 tile is a whole number of int16
    (16 * bits), such as FITQ t2p5's 2.5. Whether a codebook encodes it is the codebook's call."""
    if type(bits) is int:
        return bits > 0
    return type(bits) is float and bits > 0 and not bits.is_integer() and (16 * bits).is_integer()


def width_tag(bits):
    """``bits`` in names and keys: ``4`` -> ``"4"``, ``2.5`` -> ``"2p5"`` (no dot in a name or a path)."""
    if not is_width(bits):
        raise ValueError(f"invalid expert width {bits!r}")
    return str(bits) if type(bits) is int else str(bits).replace(".", "p")


FC1_SCALES = ("shared", "per-expert")   # routed gate / up input scales: one vector per layer, or each expert's own


def package_name(source_repo, codebook, expert_bits, *, mc, refit=False, fc1_scales="shared"):
    if not re.fullmatch(r"[a-z0-9]+", codebook) or not is_width(expert_bits) or fc1_scales not in FC1_SCALES:
        raise ValueError(f"invalid codebook {codebook!r}, expert width {expert_bits!r} or fc1 scales {fc1_scales!r}")
    token = _TOKENS.get(codebook, codebook.upper())
    variant = "-PerExpertGU" if fc1_scales == "per-expert" else ""
    return (f"{model_name(source_repo)}-{token}-K{width_tag(expert_bits).upper()}{variant}"
            + ("-REFIT" if refit else "") + ("-MC" if mc else ""))


def repo_id(source_repo, codebook, expert_bits, *, mc, refit=False, fc1_scales="shared"):
    return f"{ORGANIZATION}/{package_name(source_repo, codebook, expert_bits, mc=mc, refit=refit, fc1_scales=fc1_scales)}"
