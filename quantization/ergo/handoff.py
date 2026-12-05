"""Adopt the published Ergo snapshot without copying and verify the eight-store placement."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket

from hy4_flash.handoff import Placement, handoff, retire
from inkling2.handoff import native
from .publish import TARGET


def layout(host):
    if host not in ('raptor', 'maxq'):
        raise ValueError('Ergo adoption must run on the package host')
    return Placement(TARGET, 'ergo-mc-192', adoption_host=host, keep_ref='keep/ergo-k4-mc')


def check_adoption(output, root, stage, disks, host):
    row, = [h for h in disks['hosts'] if h['host'] == host]
    # Use the primary store as the adoption copy. The eight placement targets
    # include raptor D2/D3 and exclude both MaxQ and the raptor primary.
    store, = [d for d in row['disks'] if d['primary'] and d['healthy']]
    device = Path(store['path']).stat().st_dev
    for directory in (output, root, stage):
        path = Path(directory).absolute()
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError('no-copy staging may not traverse a symlink')
        nearest = next(p for p in (path, *path.parents) if p.exists())
        if nearest.stat().st_dev != device:
            raise ValueError('output, publication receipts and stage must share the primary adoption filesystem')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage-root', type=Path, required=True)
    parser.add_argument('--cleanup', action='store_true')
    args = parser.parse_args()
    host = socket.gethostname().split('.')[0].lower()
    placement = layout(host)
    if args.cleanup:
        result = retire(args.root, args.output, layout=placement)
    else:
        check_adoption(args.output, args.root, args.stage_root, native('disk', 'ls'), host)
        result = handoff(args.root, args.output, args.stage_root, layout=placement)
    print(json.dumps(result))
