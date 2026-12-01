import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from common import read, save, sha
from quality_input_plan import quality_input
from replay_courier_fresh import rank_source


def check(study,scorer,out):
    out.mkdir(exist_ok=False)
    plan=quality_input(study);dataset=next(iter(plan['protocol_aligned']));value=plan['protocol_aligned'][dataset]
    prepared=Path(value['prepared_metadata']['path']).parent
    assignment=np.fromfile(prepared/'assignment_strict_cap1.5.u32',dtype='<u4')
    counts=np.bincount(assignment,minlength=4096)
    order=np.argsort(assignment,kind='stable');bounds=np.r_[0,np.cumsum(counts)]
    centers=np.load(prepared/'centroids.npy');centers/=np.linalg.norm(centers,axis=1,keepdims=True)
    queries=np.load(prepared/'queries.npy')
    qpca=np.fromfile(prepared/'queries_pca.f32',dtype='<f4').reshape(400,768)
    probes=np.fromfile(prepared/'probes.u32',dtype='<u4').reshape(400,512)
    checks=[]
    for bits in [1,2]:
        info=value['codecs'][str(bits)];width=info['codec']['packed_record_bytes_with_ID']
        packed=np.memmap(info['artifacts']['.packed.bin']['path'],mode='r',dtype='u1',shape=(value['N'],width))
        capacity=value['assignment']['cap'];assert counts.max()==capacity
        reference=rank_source(info['candidates']['path'],[0,200,399])
        for qi in [0,200,399]:
            cells=np.lexsort((np.arange(4096),-(centers@queries[qi])))[:value['p']]
            assert set(cells)==set(probes[qi,:value['p']])
            prefix=out/f'b{bits}_q{qi}'
            cells.astype('<u4').tofile(str(prefix)+'.cells');qpca[qi].tofile(str(prefix)+'.query')
            with open(str(prefix)+'.clusters','wb') as f:
                for cell in cells:
                    rows=order[bounds[cell]:bounds[cell+1]]
                    records=np.asarray(packed[rows]);assert np.array_equal(records[:,:4].copy().view('<u4').reshape(-1),rows)
                    f.write(np.asarray([len(rows)],'<u4').tobytes());f.write(records.tobytes())
                    f.write(bytes((capacity-len(rows))*width))
            command=[str(scorer),info['artifacts']['.parameters.bin']['path'],str(prepared/'centroids_pca.f32'),
                str(prefix)+'.query',str(prefix)+'.clusters',str(prefix)+'.cells',str(capacity),str(width),str(value['N']),'256',str(prefix)+'.json']
            subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
            ranked=read(str(prefix)+'.json');expected=reference[qi]
            assert ranked['candidate_ids']==[v[0] for v in expected]
            assert np.array_equal(np.asarray(ranked['cosine_estimates'],'<f4'),np.asarray([v[1] for v in expected],'<f4'))
            assert ranked['pool_size']==int(counts[cells].sum())
            checks.append(dict(bits=bits,query_index=qi,p=value['p'],pool=ranked['pool_size'],ranking_sha256=sha(str(prefix)+'.json')))
    save(out/'VERIFIED.json',dict(status='PASS',dataset=dataset,checks=checks,scorer_sha256=sha(scorer),
        scope='Direct serialized records at quality-selected p, independent scorer exact candidate/FP32-score parity and CPU/GPU route membership. No new PIR implementation.'))
    return out/'VERIFIED.json'


if __name__=='__main__':check(*map(Path,sys.argv[1:4]))
