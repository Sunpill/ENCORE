"""Run the campaign's unmodified `search` binary over a full split.

The binary refuses nq > 400, so the query set is cut into chunks of at most 400 and each chunk
gets its own sliced queries_pca.f32 and probes.u32 beside symlinks to the shared corpus inputs.
Nothing about the estimator path changes: the same binary, codec and assignment are used, and the
per-chunk candidate rows are merged back with their global query row index.
"""
import argparse, hashlib, json, os, subprocess, time
from pathlib import Path

LIB = '/encore/runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu'
CHUNK = 400


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('binary')
    ap.add_argument('prepared', type=Path)
    ap.add_argument('codec_prefix')
    ap.add_argument('p', type=int)
    ap.add_argument('output', type=Path, help='output prefix; writes <output>.candidates.tsv')
    args = ap.parse_args()
    import numpy as np

    meta = json.loads((args.prepared / 'prepared.done.json').read_text())
    n, nq = meta['N'], meta['NQ']
    queries = np.fromfile(args.prepared / 'queries_pca.f32', dtype=np.float32).reshape(nq, 768)
    probes = np.fromfile(args.prepared / 'probes.u32', dtype=np.uint32).reshape(nq, 512)
    work = args.prepared.parent / 'search_chunks'
    work.mkdir(exist_ok=True)
    started = time.time()
    rows, chunks = 0, []
    env = dict(os.environ, LD_LIBRARY_PATH=LIB)
    with Path(str(args.output) + '.candidates.tsv').open('w') as merged:
        merged.write('query_row\tdocument_row\tcosine_estimate\n')
        for begin in range(0, nq, CHUNK):
            end = min(begin + CHUNK, nq)
            directory = work / ('q%06d_%06d' % (begin, end))
            if directory.exists():
                raise SystemExit('chunk directory already exists: %s' % directory)
            directory.mkdir()
            for name in ['assignment_strict_cap1.5.u32', 'centroids_pca.f32']:
                (directory / name).symlink_to((args.prepared / name).resolve())
            queries[begin:end].tofile(directory / 'queries_pca.f32')
            probes[begin:end].tofile(directory / 'probes.u32')
            target = directory / 'chunk'
            command = [args.binary, str(directory), str(n), str(end - begin), 'strict_cap1.5',
                       args.codec_prefix, str(directory / 'probes.u32'), str(args.p), str(target)]
            result = subprocess.run(command, env=env, capture_output=True, text=True)
            if result.returncode:
                raise SystemExit('search failed on %s: %s' % (directory, result.stderr[-500:]))
            info = json.loads(Path(str(target) + '.search.json').read_text())
            assert info['failure_count'] == 0 and info['all_wire_IDs_checked'] == n and info['NQ'] == end - begin
            with Path(str(target) + '.candidates.tsv').open() as f:
                assert f.readline().startswith('query_row')
                for line in f:
                    local, rest = line.split('\t', 1)
                    merged.write('%d\t%s' % (begin + int(local), rest))
                    rows += 1
            chunks.append(dict(begin=begin, end=end, pool=info['total_scored_pool_records'],
                               retained=info['retained_positions'],
                               search_sha256=sha(Path(str(target) + '.search.json'))))
            print(json.dumps(dict(chunk=len(chunks), begin=begin, end=end, rows=rows)), flush=True)
    summary = dict(status='complete', N=n, NQ=nq, p=args.p, chunk_size=CHUNK, chunks=chunks,
                   candidate_rows=rows, binary=args.binary, binary_sha256=sha(args.binary),
                   codec_prefix=args.codec_prefix,
                   candidates_sha256=sha(Path(str(args.output) + '.candidates.tsv')),
                   scope='unmodified campaign search binary, run per 400-query chunk',
                   started=started, finished=time.time())
    Path(str(args.output) + '.search.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(done=True, rows=rows, chunks=len(chunks))))


if __name__ == '__main__':
    main()
