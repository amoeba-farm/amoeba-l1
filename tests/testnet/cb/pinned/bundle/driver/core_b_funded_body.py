"""Pack the GPU-signed fixture corpus into the existing kept-body format."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from commitment_v2_model import domain, tree_hash


def kept_body(requests):
    count = len(requests)
    if not count:
        raise ValueError('an empty range has no kept body')
    head = 8 + 8 * count
    offsets = []
    records = bytearray()
    leaves = []
    leaf_domain = domain('amoeba/tensor/request-body/f1')
    for request in requests:
        offsets.append(head + len(records))
        encoded = struct.pack('<I', len(request)) + request
        records += encoded
        leaves.append(hashlib.sha256(leaf_domain + encoded).digest())
    return (struct.pack('<II', 2, count) + struct.pack(f'<{count}I', *offsets) +
            struct.pack(f'<{count}I', *range(count)) + records, tree_hash(leaves).hex())


def requests_from_kept_body(data):
    if len(data) < 8:
        raise ValueError('truncated kept body header')
    kind, count = struct.unpack_from('<II', data)
    header = 8 + 8 * count
    if kind != 2 or not count or header > len(data):
        raise ValueError('invalid kept body header')
    offsets = struct.unpack_from(f'<{count}I', data, 8) + (len(data),)
    if offsets[0] < header:
        raise ValueError('kept body record overlaps the index')
    requests = []
    for start, end in zip(offsets, offsets[1:]):
        if start + 4 > end or end > len(data) or struct.unpack_from('<I', data, start)[0] != end - start - 4:
            raise ValueError('invalid kept body record offsets')
        requests.append(data[start+4:end])
    return requests


def export_funded_bodies(path, requests, genesis, terms, collateral, width, grants):
    path = Path(path)
    if width <= 0 or len(requests) <= grants:
        raise ValueError('funded body export requires a positive width and funded requests')
    path.mkdir(parents=True, exist_ok=False)
    ranges = []

    def write(name, begin, end):
        body, root = kept_body(requests[begin:end])
        (path / name).write_bytes(body)
        return dict(file=name, begin=begin, end=end, bytes=len(body), root=root,
                    sha256=hashlib.sha256(body).hexdigest())

    bootstrap = write('grants.body', 0, grants)
    for begin in range(grants, len(requests), width):
        end = min(begin + width, len(requests))
        ranges.append(write(f'{len(ranges):04}.body', begin, end))
    manifest = dict(genesis=genesis, terms=terms, collateral=collateral, bootstrap=bootstrap, ranges=ranges)
    (path / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return dict(exported_orders=len(requests) - grants, ranges=len(ranges), width=width,
                signed_body_bytes=sum(row['bytes'] for row in ranges), directory=str(path))


def pair_ranges(source, output, pair_count):
    """Double the width of consecutive funded ranges using their original signed requests."""
    manifest = json.loads((source / 'manifest.json').read_text())
    ranges = manifest['ranges']
    if pair_count is None:
        if len(ranges) % 2:
            raise ValueError('the source has an unpaired range')
        pair_count = len(ranges) // 2
    if not 0 < pair_count <= len(ranges) // 2:
        raise ValueError('the requested number of pairs exceeds the signed corpus')
    if output.exists():
        raise FileExistsError(output)

    bootstrap = manifest['bootstrap']
    width = ranges[0]['end'] - ranges[0]['begin']
    if width <= 0:
        raise ValueError('source range width must be positive')

    def read_body(row):
        body = (source / row['file']).read_bytes()
        if len(body) != row['bytes'] or hashlib.sha256(body).hexdigest() != row['sha256']:
            raise ValueError(f"invalid source body {row['file']}")
        return body

    with TemporaryDirectory(dir=output.parent, prefix=f'.{output.name}-') as temporary:
        staged = Path(temporary) / 'corpus'
        staged.mkdir()
        (staged / bootstrap['file']).write_bytes(read_body(bootstrap))
        shutil.copyfile(source / 'authority.bin', staged / 'authority.bin')
        combined = []
        for pair in range(pair_count):
            begin = bootstrap['end'] + 2 * pair * width
            requests = []
            for half, row in enumerate(ranges[2 * pair:2 * pair + 2]):
                if row['begin'] != begin + half * width or row['end'] != row['begin'] + width:
                    raise ValueError(f'noncontiguous or unequal source range in pair {pair}')
                half_requests = requests_from_kept_body(read_body(row))
                if len(half_requests) != width:
                    raise ValueError(f'kept-body count differs from index in pair {pair}')
                requests.extend(half_requests)
            body, root = kept_body(requests)
            name = f'{pair:04}.body'
            (staged / name).write_bytes(body)
            combined.append(dict(file=name, begin=begin, end=begin + 2 * width,
                                 bytes=len(body), root=root, sha256=hashlib.sha256(body).hexdigest()))
        manifest['ranges'] = combined
        (staged / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        staged.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=pair_ranges.__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pairs', type=int, help='use only this number of source pairs')
    args = parser.parse_args()
    pair_ranges(args.source, args.output, args.pairs)
