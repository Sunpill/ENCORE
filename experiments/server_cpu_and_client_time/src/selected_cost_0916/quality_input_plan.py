from pathlib import Path
import math
from common import read, sha


def quality_input(study):
    study=Path(study)
    complete=read(study/'COMPLETE.json')
    assert complete['status']=='PASS' and not complete['gate'] and complete['NQ']==400
    prepared=study/'sweep_prepared';meta=read(prepared/'prepared.done.json')
    selection=read(study/'SELECTION.json');p=selection['p']
    assert sha(study/'A1/results.json')==selection['A1_results_sha256']
    for phase in ['A1','A2']:
        audit=read(study/phase/'VERIFIED.json')
        assert sha(study/phase/'VERIFIED.json')==complete[phase+'_verified_sha256']
        assert audit['status']=='PASS' and sha(study/phase/'results.json')==audit['results_sha256']
    assert complete['N']==meta['N']==meta['full_N'] and meta['probe_stride']==512
    def prepared_item(name):
        expected=meta['artifacts'][name]['sha256']
        assert sha(prepared/name)==expected,name
        return dict(path=str(prepared/name),recorded_sha256=expected)
    def item(path):return dict(path=str(path),sha256=sha(path))
    a2=read(study/'A2_candidates.json')
    codecs={}
    for bits in [1,2]:
        prefix=study/'codecs'/f'strict_cap1.5__saq_b{bits}'
        config=next(c for c in a2['configs'] if c['selector']==f'saq_b{bits}' and c['p']==p)
        candidate=study/'candidate_files'/f'strict_cap1.5__saq_b{bits}__p{p}.candidates.tsv'
        assert sha(candidate)==config['candidate_file_sha256']
        codec=read(Path(str(prefix)+'.codec.json'))
        assert codec['N']==meta['N'] and codec['serialized_all_bytes_equal'] and codec['packed_roundtrip_mismatches']==0
        artifacts={s:dict(path=str(prefix)+s,recorded_sha256=sha(str(prefix)+s))
                   for s in ['.packed.bin','.parameters.bin','.codec.json']}
        codecs[str(bits)]=dict(codec=codec,artifacts=artifacts,
            candidates=dict(path=str(candidate),recorded_sha256=config['candidate_file_sha256']))
    value=dict(N=meta['N'],p=p,probe_stride=meta['probe_stride'],
        assignment=dict(cap=math.ceil(1.5*meta['N']/4096)),
        prepared_metadata=item(prepared/'prepared.done.json'),
        prepared_inputs={n:prepared_item(n) for n in ['queries_pca.f32','centroids_pca.f32','probes.u32','assignment_strict_cap1.5.u32']},
        query_id_source=item(prepared/'query_ids.json'),query_text_source=item(prepared/'query_texts.json'),
        ce_model_metadata=item(study/'A1/model_metadata.json'),codecs=codecs,
        precision=complete['precision'],quality_complete=item(study/'COMPLETE.json'),selection=item(study/'SELECTION.json'))
    return dict(protocol_aligned={complete['dataset']:value})
