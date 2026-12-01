import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

from common import read, save, sha


def direct(store, ids):
    with Path(store['path']).open('rb') as stream:
        result = []
        for pid in ids:
            stream.seek(pid * store['record_bytes'])
            part = stream.read(store['record_bytes'])
            assert len(part) == store['record_bytes']
            result.append(part)
    return b''.join(result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--replay', type=Path, required=True)
    p.add_argument('--pir-source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    assert not args.out.exists()
    sys.path.insert(0, str(args.pir_source.resolve()))
    from fresh_pir import verify_report, verify_unique_keys
    manifest, root = read(args.manifest), args.replay
    complete, results, inputs = read(root / 'COMPLETE.json'), read(root / 'RESULTS.json'), read(root / 'INPUTS.json')
    assert complete['status'] == 'PASS' and sha(root / 'RESULTS.json') == complete['results_sha256']
    assert sha(args.manifest) == inputs['manifest_sha256']
    assert sha(args.pir_source / 'fresh_pir.py') == inputs['fresh_pir_sha256']
    reports = [read(root / f'{name}.report.json') for name in ['cluster', 'text']]
    cells = [row['cells'] for row in inputs['routing']]
    text_ids = [row['requested_text_ids'] for row in results['rows']]
    for name, report, requested in zip(['cluster', 'text'], reports, [cells, text_ids], strict=True):
        verify_report(report, requested, inputs['shapes'][name])
        config = read(root / f'{name}.config.json')
        assert config['privacy_mode'] == 'fresh_secret_per_physical_request' and 'keys_path' not in config
    keys = verify_unique_keys(reports)
    assert keys == results['fresh_physical_key_count'] == complete['fresh_physical_key_count']
    assignment_path = manifest['validated_inputs']['assignment_strict_cap1.5.u32']['path']
    packed_path = manifest['validated_inputs']['.packed.bin']['path']
    assert sha(assignment_path) == manifest['validated_inputs']['assignment_strict_cap1.5.u32']['sha256']
    assert sha(packed_path) == manifest['validated_inputs']['.packed.bin']['sha256']
    assignment = np.fromfile(assignment_path, dtype='<u4')
    counts = np.bincount(assignment, minlength=manifest['cells'])
    packed = np.memmap(packed_path, mode='r', dtype='u1', shape=(manifest['documents'], manifest['packed_record_bytes']))
    dtype = np.dtype([('length', '<u4'), ('records', 'u1', (manifest['capacity'], manifest['packed_record_bytes']))])
    assert dtype.itemsize == manifest['stores']['cluster']['record_bytes']
    reference_path = manifest['recorded_candidates']['path']
    assert sha(reference_path) == manifest['recorded_candidates']['recorded_sha256']
    reference = {}
    wanted = {row['query_index'] for row in results['rows']}
    with Path(reference_path).open() as stream:
        assert next(stream).strip() == 'query_row\tdocument_row\tcosine_estimate'
        for line in stream:
            qi, pid, value = line.split()
            if int(qi) in wanted:
                reference.setdefault(int(qi), []).append((int(pid), float(value)))
    query_texts = read(manifest['query_texts'])
    checked_records = 0
    audit_rows = []
    for pos, row in enumerate(results['rows']):
        qi = row['query_index']
        served = (root / f'cluster.q{pos}.bin').read_bytes()
        assert served == direct(manifest['stores']['cluster'], cells[pos])
        raw_records = np.frombuffer(served, dtype=dtype)
        owners = []
        for value, cell in zip(raw_records, cells[pos], strict=True):
            length = int(value['length'])
            assert length == counts[cell]
            code = value['records'][:length]
            ids = code[:, :4].copy().view('<u4').reshape(-1)
            assert np.all(assignment[ids] == cell) and np.array_equal(code, packed[ids])
            assert not np.any(value['records'][length:])
            owners.extend(ids.tolist()); checked_records += length
        assert len(owners) == len(set(owners))
        rank = read(root / f'q{qi}.SAQ_RANKING.json')
        expected = reference[qi]
        assert rank['pool_size'] == len(owners)
        assert rank['candidate_ids'] == row['candidate_ids'] == [x[0] for x in expected]
        assert set(row['candidate_ids']).issubset(owners)
        assert np.array_equal(np.asarray(rank['cosine_estimates'], np.float32), np.asarray([x[1] for x in expected], np.float32))
        raw = (root / f'text.q{pos}.bin').read_bytes()
        ids = row['requested_text_ids']
        assert len(ids) == len(set(ids)) == 256
        assert raw == direct(manifest['stores']['text'], ids)
        assert ids[:len(row['candidate_ids'])] == row['candidate_ids']
        ce = read(root / f'q{qi}.CE.json')
        assert ce['all_ids'] == ids and ce['raw_records_sha256'] == hashlib.sha256(raw).hexdigest()
        assert ce['query_text_sha256'] == hashlib.sha256(query_texts[row['qid']].encode()).hexdigest()
        scores = np.asarray(ce['all_scores'], dtype='<f4')
        assert len(scores) == 256 and np.isfinite(scores).all()
        assert hashlib.sha256(scores.tobytes()).hexdigest() == ce['scores_sha256']
        genuine = set(row['candidate_ids'])
        order = sorted((j for j, pid in enumerate(ids) if pid in genuine), key=lambda j: (-float(scores[j]), ids[j]))[:10]
        assert row['top10'] == ce['top10'] == [ids[j] for j in order]
        assert np.array_equal(np.asarray(row['top10_scores'], np.float32), scores[order])
        for j, expected_hash in enumerate(ce['text_sha256']):
            text = raw[j * 2048:(j + 1) * 2048].rstrip(b'\0').decode('utf-8')
            assert hashlib.sha256(text.encode('utf-8')).hexdigest() == expected_hash
        assert row['serialized_online_upload_B'] == sum(report['queries'][pos]['serialized_query_B'] for report in reports)
        assert row['serialized_response_B'] == sum(report['queries'][pos]['serialized_response_B'] for report in reports)
        audit_rows.append(dict(query_index=qi, qid=row['qid'], full_selected_pool_records=len(owners),
            exact_original_candidate_sequence=True, exact_original_estimator_float32=True,
            returned_text_records=len(ids), recomputed_ce_top10=True,
            saq_ranking_sha256=sha(root / f'q{qi}.SAQ_RANKING.json'), ce_sha256=sha(root / f'q{qi}.CE.json')))
    save(args.out, dict(status='PASS', rows=audit_rows, returned_saq_records_checked=checked_records,
        unique_physical_expansion_keys=keys, manifest_sha256=sha(args.manifest),
        results_sha256=sha(root / 'RESULTS.json'), source_sha256=sha(__file__),
        scope='Independent returned-record/cell/original-packed-code equality and original SAQ candidate/score trace parity; fresh-key transcript shape/accounting; CE score-hash and top10 recomputation. No repeated CE inference or cryptographic security proof.'))
    print(args.out)


if __name__ == '__main__':
    main()
