import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'eval_alignment'))
from remote_io import remote

COLLECTED = HERE.parent / 'parallel_native_fast' / 'completed_results'
WORKSPACE = HERE.parents[4]
TABLE = WORKSPACE / 'manuscript/evaluation/table_data.json'
DATASETS = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
manifest = json.loads((COLLECTED / 'COLLECTION_MANIFEST.json').read_text())
requests = []
for name in DATASETS:
    prefix = f'datasets/{name}/index/'
    requests.append({
        'dataset': name,
        'index': str(PurePosixPath(manifest[prefix + 'INPUTS.json']['remote']).parent),
        'input_sha256': manifest[prefix + 'INPUTS.json']['sha256'],
        'encode_sha256': manifest[prefix + 'ENCODE_COMPLETE.json']['sha256'],
        'invert_path': manifest[prefix + 'INVERT_COMPLETE.json']['remote'],
        'invert_sha256': manifest[prefix + 'INVERT_COMPLETE.json']['sha256'],
    })

CODE = '''import hashlib,json,sys,time
from pathlib import Path
import numpy as np
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]
for req in json.loads(sys.argv[1]):
    p=Path(req['index'])
    assert sha(p/'INPUTS.json') == req['input_sha256']
    assert sha(p/'ENCODE_COMPLETE.json') == req['encode_sha256']
    assert sha(Path(req['invert_path'])) == req['invert_sha256']
    inputs=json.loads((p/'INPUTS.json').read_text())
    complete=json.loads((p/'ENCODE_COMPLETE.json').read_text())
    invert=json.loads(Path(req['invert_path']).read_text())
    chunks=json.loads((p/'chunks_manifest.json').read_text())
    assert sha(p/'chunks_manifest.json') == complete['manifest_sha256']
    assert len(chunks) == complete['chunks']
    totals={n:0 for n in ['codes.u32','residual_b1.u8','residual_b2.u8']}
    allocated={n:0 for n in totals}
    file_rows=[]; ntokens=ndocs=0; maxlen=0
    for c in chunks:
        assert c['first_doc']==ndocs and c['first_token']==ntokens
        cp=p/'chunks'/f"{c['chunk']:06d}"
        lengths=np.load(cp/'doclens.npy')
        assert len(lengths)==c['documents'] and int(lengths.sum())==c['tokens']
        assert len(lengths)>0 and int(lengths.max())<=inputs['model']['doc_maxlen']
        maxlen=max(maxlen,int(lengths.max()))
        ntokens+=c['tokens'];ndocs+=c['documents']
        for fn,bytes_per_token in [('codes.u32',4),('residual_b1.u8',16),('residual_b2.u8',32)]:
            stat=(cp/fn).stat()
            expected=c['tokens']*bytes_per_token
            assert stat.st_size==c['files'][fn]['bytes']==expected
            totals[fn]+=stat.st_size;allocated[fn]+=stat.st_blocks*512
            file_rows.append({'file':str(cp/fn),'bytes':stat.st_size,'allocated_bytes':stat.st_blocks*512,'mtime_ns':stat.st_mtime_ns,'manifest_sha256':c['files'][fn]['sha256']})
    assert ntokens==complete['tokens']==invert['tokens']
    assert ndocs==complete['documents']==inputs['documents']==invert['documents']
    rows.append({'dataset':req['dataset'],'index_path':str(p),'documents':ndocs,'tokens':ntokens,'chunks':len(chunks),'max_document_tokens':maxlen,'mean_document_tokens':ntokens/ndocs,'model':inputs['model'],'logical_file_bytes':totals,'filesystem_allocated_bytes':allocated,'b1_code_plus_residual_bytes':totals['codes.u32']+totals['residual_b1.u8'],'b2_code_plus_residual_bytes':totals['codes.u32']+totals['residual_b2.u8'],'files':file_rows,'metadata_provenance':req,'manifest_sha256':complete['manifest_sha256'],'checks':{'source_metadata_hashes':True,'chunk_manifest_hash':True,'chunk_document_and_token_contiguity':True,'chunk_doclength_sum_matches_tokens':True,'all_code_and_residual_stat_sizes_match_manifest_and_formula':True,'encode_invert_input_document_token_counts_match':True,'token_payload_content_rehashed':False}})
print(json.dumps({'host':'SERVER','checked_unix':time.time(),'read_only':True,'rows':rows}))
'''
evidence = remote(CODE, json.dumps(requests), timeout=60)
table = json.loads(TABLE.read_text())
for row in evidence['rows']:
    fresh = table['fresh'][row['dataset']]
    assert fresh['N'] == row['documents']
    saq = next(x for x in fresh['storage'] if x['nominal_average_bits'] == 2)
    b = saq['embedding_db_bytes']
    row['courier_saq2_padded_embedding_db'] = saq
    row['b1_payload_divided_by_courier_saq2_db'] = row['b1_code_plus_residual_bytes'] / b
    row['b2_payload_divided_by_courier_saq2_db'] = row['b2_code_plus_residual_bytes'] / b
evidence['courier_table_provenance'] = {'path': str(TABLE), 'sha256': hashlib.sha256(TABLE.read_bytes()).hexdigest()}
evidence['scope'] = {
    'reported_native_bytes': 'Logical on-disk code plus residual file sizes, validated by per-file stat; not filesystem-allocated block totals.',
    'native_formula': 'tokens * (4 + 128 * residual_bits / 8); uint32 centroid code and 1- or 2-bit residual per 128-dimensional token vector.',
    'native_excluded': ['shared codec', 'document lengths and IDs', 'document offsets', 'inverted postings and offsets', 'PBC / PIR padding', 'document text database', 'PIR hints'],
    'courier_included': 'SAQ2 packed records, per-record metadata and cluster padding as stored in the existing table_data.json embedding_db_bytes field.',
    'interpretation': 'Representation-volume comparison only; it is not a matched complete-index storage, PIR database, client-storage, communication, latency, or end-to-end private-retrieval measurement.',
    'tokens_definition': 'Encoded document vectors after tokenizer truncation to at most 300 tokens including CLS, document marker, and SEP; padding and punctuation are masked out. These are stored token vectors, not whitespace word counts or untruncated source token counts.',
}
(HERE / 'native_storage_evidence.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
lines = [
    '# Native ColBERTv2 representation volume evidence',
    '',
    'Six full-corpus indexes were inspected read-only on SERVER. Every code and residual file size matches its existing chunk manifest and the expected token count. The manifest, INPUTS, ENCODE_COMPLETE and INVERT_COMPLETE hashes match the collected completed-results provenance. Each chunk document-length sum also matches its token count.',
    '',
    '| Dataset | Mean stored tokens/doc | ColBERTv2 1-bit (GiB) | ColBERTv2 2-bit (GiB) | COURIER SAQ2 padded DB (GiB) | Payload/SAQ2 DB (1-bit / 2-bit) |',
    '|---|---:|---:|---:|---:|---:|',
]
for r in evidence['rows']:
    lines.append(f"| {r['dataset']} | {r['mean_document_tokens']:.1f} | {r['b1_code_plus_residual_bytes']/2**30:.2f} | {r['b2_code_plus_residual_bytes']/2**30:.2f} | {r['courier_saq2_padded_embedding_db']['embedding_db_bytes']/2**30:.2f} | {r['b1_payload_divided_by_courier_saq2_db']:.2f} / {r['b2_payload_divided_by_courier_saq2_db']:.2f} |")
lo1=min(r['b1_payload_divided_by_courier_saq2_db'] for r in evidence['rows'])
hi1=max(r['b1_payload_divided_by_courier_saq2_db'] for r in evidence['rows'])
lo2=min(r['b2_payload_divided_by_courier_saq2_db'] for r in evidence['rows'])
hi2=max(r['b2_payload_divided_by_courier_saq2_db'] for r in evidence['rows'])
lines += [
    '',
    f'The unpadded token code+residual payload is {lo1:.2f}–{hi1:.2f} times (1-bit) or {lo2:.2f}–{hi2:.2f} times (2-bit) the existing COURIER SAQ2 cluster-padded embedding database size. This supports a representation-volume tradeoff arising from many token vectors per document, without converting it into a PIR speedup or a complete-system storage claim.',
    '',
    'Suggested caption: “Representation payload on the complete corpora (GiB). Native ColBERTv2 columns count a 4-byte centroid code plus 16/32 residual bytes per stored token for 1/2-bit residuals. They exclude lookup structures, shared codec, document text, and PIR padding. COURIER reports its SAQ2 embedding database including record metadata and cluster padding; the columns are representation volumes, not matched complete-index or private-retrieval measurements.”',
    '',
    'Stored tokens include CLS, the document marker and SEP. Tokenization truncates documents to at most 300 tokens including these markers; padding and punctuation are excluded by the native encoder. Do not describe the average as original document length or the number of natural-language words.',
    '',
    'Payload contents were not reread and rehashed in this bounded metadata audit. Existing per-file hashes are recorded as manifest provenance, while current stat sizes and document lengths were checked. Filesystem block allocation is recorded separately in JSON but is not used in the table.',
]
(HERE / 'NATIVE_STORAGE_EVIDENCE.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
print('\n'.join(lines))
