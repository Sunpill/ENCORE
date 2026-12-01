import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
OLD = Path('/encore/runs/followup_0917/baselines')
GO = '/encore/base/goroot/go/bin/go'
PY = '/encore/base/micromamba/envs/encbench/bin/python'


def main():
    out = ROOT/'baselines_v3'
    out.mkdir(exist_ok=False)
    os.sched_setaffinity(0,set(range(24,40)))
    env = dict(os.environ, PATH=str(Path(GO).parent)+':'+os.environ['PATH'],
        GOPATH=str(OLD/'gopath'), GOMODCACHE=str(OLD/'gomodcache'), GOCACHE=str(OLD/'gocache'),
        GOMAXPROCS='16', GOFLAGS='-p=4', CGO_ENABLED='1',
        CGO_CXXFLAGS=f'-std=c++20 -I{OLD}/prefix/include -I{OLD}/prefix/include/SEAL-4.1',
        CGO_CFLAGS=f'-I{OLD}/prefix/include', CGO_LDFLAGS=f'-L{OLD}/prefix/lib -L{OLD}/prefix/lib64 -lstdc++',
        LD_LIBRARY_PATH=f'{OLD}/prefix/lib:{OLD}/prefix/lib64',
        OMP_NUM_THREADS='16', OPENBLAS_NUM_THREADS='16', MKL_NUM_THREADS='16', PACMANN_GRAPH_THREADS='16',
        CUDA_VISIBLE_DEVICES='')

    def run(name, cmd, cwd=ROOT, extra=None, timeout=14400):
        (out/'STATUS.json').write_text(json.dumps(dict(phase=name, pid=os.getpid(), started=time.time(), command=list(map(str,cmd)))))
        with (out/(name+'.log')).open('x') as f:
            subprocess.run(list(map(str,cmd)),cwd=cwd,env=env|dict(extra or {}),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=timeout)

    for name in ['tiptoe','pacmann']:
        shutil.copytree(OLD/'work'/name, out/name)
    mod = out/'tiptoe/go.mod'
    mod.write_text(mod.read_text().replace('../../repos/underhood', str(OLD/'repos/underhood')))
    tip = out/'tiptoe/search/protocol/matched_baseline_test.go'
    s = tip.read_text().replace(', 192, 5)', ', 768, 4)').replace('/192', '/768')
    assert '), 768, 4)' in s and '/768' in s
    tip.write_text(s)
    graph = out/'pacmann/graph_build.go'
    s = graph.read_text().replace('192','768')
    graph.write_text(s)
    run('build_tiptoe',[GO,'test','-c','-o',out/'tiptoe.test','./search/protocol'],out/'tiptoe')
    run('build_graph',[GO,'build','-o',out/'pacmann_graph','graph_build.go'],out/'pacmann')
    run('prepare_smoke',[PY,ROOT/'prepare_denseon.py',out/'smoke','--smoke'])
    timed = dict(GOMAXPROCS='8',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8')
    run('tiptoe_smoke',['taskset','-c','24-31',out/'tiptoe.test','-test.run','^TestMatchedBaseline$','-test.v','-test.timeout','20m'],
        extra=timed|dict(MATCHED_INPUT=str(out/'smoke'),MATCHED_OUTPUT=str(out/'smoke_result'),MATCHED_QUERY_LIMIT='3'))
    assert (out/'smoke_result/COMPLETE.json').exists()
    run('prepare_full',[PY,ROOT/'prepare_denseon.py',out/'inputs'])
    run('graph',[out/'pacmann_graph','-input',out/'inputs/pacmann_documents.fvecs','-n','2681468'])
    # Time one system at a time after all quality workers finish; no concurrent benchmark actors.
    datasets = ['nq','hotpotqa','msmarco','fever','climate-fever','dbpedia']
    assert all((ROOT/'quality'/d/'COMPLETE.json').exists() for d in datasets)
    run('tiptoe',['taskset','-c','24-31',out/'tiptoe.test','-test.run','^TestMatchedBaseline$','-test.v','-test.timeout','4h'],
        extra=timed|dict(MATCHED_INPUT=str(out/'inputs'),MATCHED_OUTPUT=str(out/'tiptoe_results')))
    assert (out/'tiptoe_results/COMPLETE.json').exists()
    result=out/'pacmann_results'
    result.mkdir()
    run('pacmann',['taskset','-c','24-31',OLD/'bin/pacmann','-n','2681468','-d','768','-m','32','-k','100','-q','400',
        '-input',out/'inputs/pacmann_documents.fvecs','-query',out/'inputs/pacmann_queries.fvecs',
        '-output',result/'rankings.txt','-report',result/'cost_report.txt','-step','20','-parallel','3','-rtt','0'],extra=timed)
    (out/'COMPLETE.json').write_text(json.dumps(dict(status='EXECUTION_COMPLETE_PENDING_METRIC_AUDIT',finished=time.time(),
        common_cores=list(range(24,32)),dimension=768,query_count=400,model='DenseOn',
        scope='Actual adapted public implementations; original PIR backends; no CE; no text retrieval; no full E2E claim',
        source_sha256=hashlib.file_digest(open(__file__,'rb'),'sha256').hexdigest()),indent=2))


if __name__ == '__main__':
    main()
