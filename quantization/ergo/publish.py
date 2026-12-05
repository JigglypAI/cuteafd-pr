"""Publish the numerically complete, independently sealed Ergo MC package via HTTP LFS."""
from pathlib import Path
import sys

from hub_requirements import HUB_VERSION, require_qualified_hub, use_http_lfs

from hy4_flash.publish import run_cli, validate_mc
from inkling2.publish import PublicationTarget
from .recipe import SOURCE_REPO, SOURCE_REVISION, TARGET_REPO


def validate(output, state, audit):
    required = {'.gitattributes', 'LICENSE.md', 'per-module-errors.csv'}
    if not required <= set(state['new_files']) or not required <= audit['new_file_sha256'].keys():
        raise ValueError('sealed license, diagnostics and LFS attributes required for Ergo')
    return validate_mc(output, state, audit, repo=SOURCE_REPO, revision=SOURCE_REVISION)


TARGET = PublicationTarget(TARGET_REPO, 'ergo', 'Publish calibrated Ergo K4 multi-core checkpoint', validate)


def check_runtime():
    import huggingface_hub
    use_http_lfs()
    require_qualified_hub()
    if (huggingface_hub.__version__ != HUB_VERSION
            or not Path(huggingface_hub.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())):
        raise ValueError('publication requires the qualified Hub SDK installed in this task venv')


if __name__ == '__main__':
    check_runtime()
    run_cli(TARGET, SOURCE_REVISION)
