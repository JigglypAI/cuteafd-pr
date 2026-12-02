"""Publish the numerically complete, independently sealed Ergo MC package via HTTP LFS."""
from hub_requirements import use_http_lfs

from hy4_flash.publish import run_cli, validate_mc
from inkling2.publish import PublicationTarget
from .recipe import SOURCE_REPO, SOURCE_REVISION, TARGET_REPO


def validate(output, state, audit):
    required = {'.gitattributes', 'LICENSE.md', 'per-module-errors.csv'}
    if not required <= set(state['new_files']) or not required <= audit['new_file_sha256'].keys():
        raise ValueError('sealed license, diagnostics and LFS attributes required for Ergo')
    return validate_mc(output, state, audit, repo=SOURCE_REPO, revision=SOURCE_REVISION)


TARGET = PublicationTarget(TARGET_REPO, 'ergo', 'Publish calibrated Ergo K4 multi-core checkpoint', validate)


if __name__ == '__main__':
    use_http_lfs()
    run_cli(TARGET, SOURCE_REVISION)
