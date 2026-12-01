import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import resource


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--stage', choices=['build','input_smoke','crypto_smoke','prepare_nq','pacmann_graph_nq','tiptoe_nq','pacmann_nq'], required=True)
    args = p.parse_args()
    root, stage = args.root, args.stage
    source = Path(__file__).resolve().parent
    job = root/'jobs'/stage
    if (job/'COMPLETE.json').exists():
        completed=json.loads((job/'COMPLETE.json').read_text())
        for name,digest in completed['source_sha256'].items():
            if name.endswith('.go') or name in ['prepare_ann_inputs.py','collect_quality.py']:
                assert hashlib.sha256((source/name).read_bytes()).hexdigest()==digest
        if stage=='build':
            proof=json.loads((root/'BUILD_VERIFIED.json').read_text())
            for path,digest in proof['binary_sha256'].items():
                assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
        print(json.dumps(dict(stage=stage,reused_verified_completion=True)))
        return
    prep = os.environ.get('COURIER_PREP_SLOT') == '1'
    assert (prep and stage in ['build','input_smoke','crypto_smoke']) or os.environ.get('COURIER_QUIET_SLOT') == '1'
    if prep:
        os.sched_setaffinity(0,{68})
        os.nice(10)
        resource.setrlimit(resource.RLIMIT_AS,(16<<30,16<<30))
    pid = Path('/proc/3400594/stat')
    if pid.exists() and not prep:
        stat=pid.read_text().split()
        assert stat[21] != '67512449' or stat[2]=='Z', 'Existing InsPIRe timed campaign still owns the CPUs'
    job.mkdir(parents=True, exist_ok=False)
    (job/'OWNER.json').write_text(json.dumps(dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],stage=stage)))
    prefix, go = root/'prefix', '/encore/base/goroot/go/bin/go'
    env = os.environ.copy()
    env.update(PATH=str(Path(go).parent)+':'+env.get('PATH',''),GOPATH=str(root/'gopath'),GOMODCACHE=str(root/'gomodcache'),
        GOCACHE=str(root/'gocache'),GOMAXPROCS='16' if not prep and stage in ['build','prepare_nq','pacmann_graph_nq'] else '1', GOFLAGS='-p=1' if prep else '-p=4',
        PACMANN_GRAPH_THREADS='16' if not prep and stage=='pacmann_graph_nq' else '1',
        CGO_ENABLED='1', CGO_CXXFLAGS=f'-std=c++20 -I{prefix}/include -I{prefix}/include/SEAL-4.1',
        CGO_CFLAGS=f'-I{prefix}/include',CGO_LDFLAGS=f'-L{prefix}/lib -L{prefix}/lib64 -lstdc++',
        LD_LIBRARY_PATH=f'{prefix}/lib:{prefix}/lib64:'+env.get('LD_LIBRARY_PATH',''),
        OMP_NUM_THREADS='16' if stage=='prepare_nq' else '1',OPENBLAS_NUM_THREADS='16' if stage=='prepare_nq' else '1',MKL_NUM_THREADS='16' if stage=='prepare_nq' else '1')
    commands = []
    def run(cmd, cwd=root, extra=None, timeout=7200):
        i = len(commands);commands.append(dict(command=list(map(str,cmd)),cwd=str(cwd)))
        with (job/f'{i:02d}.log').open('x') as log:
            result = subprocess.run(list(map(str,cmd)),cwd=cwd,env=env|dict(extra or {}),stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
        (job/'COMMANDS.json').write_text(json.dumps(commands,indent=2))
        assert result.returncode==0, f'Stage {stage} command {i} failed; see {job}/{i:02d}.log'
    start = time.time()
    if stage=='build':
        for name,flags in [('seal',['-DSEAL_THROW_ON_TRANSPARENT_CIPHERTEXT=OFF','-DSEAL_USE_INTEL_HEXL=ON','-DSEAL_BUILD_TESTS=OFF','-DSEAL_BUILD_EXAMPLES=OFF','-DBUILD_SHARED_LIBS=ON']),('ngt',['-DNGT_QBG_DISABLED=ON'])]:
            build=root/'build'/name
            run(['cmake','-S',root/'repos'/name,'-B',build,'-DCMAKE_BUILD_TYPE=Release',f'-DCMAKE_INSTALL_PREFIX={prefix}',*flags])
            run(['cmake','--build',build,'--parallel','1' if prep else '8'])
            run(['cmake','--install',build])
        # Underhood names the static SEAL target; expose the identical shared build by that linker name.
        seal_alias=prefix/'lib/libseal-4.1.so'
        if not seal_alias.exists():
            seal_alias.symlink_to('libseal.so')
        hnsw=next((root/'gomodcache/github.com/evan176').glob('hnswgo@*'))
        if not (root/'work/hnswgo').exists():
            shutil.copytree(hnsw,root/'work/hnswgo')
        for path in (root/'work/hnswgo').rglob('*'):
            path.chmod(0o755 if path.is_dir() else 0o644)
        (root/'work/hnswgo').chmod(0o755)
        run(['make','-j','1' if prep else '4'],root/'work/hnswgo')
        (prefix/'lib').mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/'work/hnswgo/libhnsw.so',prefix/'lib/libhnsw.so')
        shutil.copy2(source/'matched_binary.go',root/'work/tiptoe/search/corpus/matched_binary.go')
        shutil.copy2(source/'matched_baseline_test.go',root/'work/tiptoe/search/protocol/matched_baseline_test.go')
        shutil.copy2(source/'matched_pacmann_test.go',root/'work/pacmann/matched_pacmann_test.go')
        shutil.copy2(source/'graph_build.go',root/'work/pacmann/graph_build.go')
        graph_source=root/'work/pacmann/graphann/build_graph.go'
        original=graph_source.read_text()
        assert original.count('ngt.CreateAndSaveIndex(graphBuildThreads(runtime.NumCPU()))')==1
        assert 'os.Getenv("PACMANN_GRAPH_THREADS")' in original
        (root/'bin').mkdir()
        for name in ['tiptoe','pacmann']:
            run([go,'mod','download'],root/'work'/name)
        run([go,'test','-c','-o',root/'bin/tiptoe.test','./search/protocol'],root/'work/tiptoe')
        run([go,'build','-o',root/'bin/pacmann','private-search.go'],root/'work/pacmann')
        run([go,'build','-o',root/'bin/pacmann_graph','graph_build.go'],root/'work/pacmann')
        run([go,'test','-c','-o',root/'bin/pacmann_gate.test','private-search.go','matched_pacmann_test.go'],root/'work/pacmann')
    elif stage in ['input_smoke','prepare_nq']:
        small=stage=='input_smoke'
        existing=root/'input_smoke_v7/nq/COMPLETE.json'
        if small and existing.exists():
            result=json.loads(existing.read_text())
            assert result['script_sha256']==hashlib.sha256((source/'prepare_ann_inputs.py').read_bytes()).hexdigest()
            proof=json.loads((root/'INPUT_SMOKE_V7_VERIFIED.json').read_text())
            assert proof['input_smoke_pass'] and proof['official_transform_exact_match']
            for name,record in result['files'].items():
                assert hashlib.sha256((existing.parent/name).read_bytes()).hexdigest()==record['sha256']
        else:
            run([sys.executable,source/'prepare_ann_inputs.py','--root',root,'--dataset','nq','--group','smoke_v3' if small else 'encodings',
                 '--out-group','input_smoke_v7' if small else 'inputs','--clusters','8' if small else '1280','--threads','1' if small else '16'],timeout=14400)
    elif stage=='crypto_smoke':
        (root/'crypto_smoke').mkdir()
        run([root/'bin/pacmann_gate.test','-test.run','^TestMatchedPrivateRecordGate$','-test.v','-test.timeout','20m'])
        run([root/'bin/tiptoe.test','-test.run','^TestMatchedBaseline$','-test.v','-test.timeout','20m'],extra={'MATCHED_INPUT':str(root/'input_smoke_v7/nq'),'MATCHED_OUTPUT':str(root/'crypto_smoke/tiptoe'),'MATCHED_QUERY_LIMIT':'3'})
        assert (root/'crypto_smoke/tiptoe/COMPLETE.json').exists(), 'Upstream TestMain omits os.Exit; require explicit pass marker'
    elif stage=='pacmann_graph_nq':
        run([root/'bin/pacmann_graph','-input',root/'inputs/nq/pacmann_documents.fvecs','-n','2681468'],timeout=28800)
    else:
        assert (root/'jobs/crypto_smoke/COMPLETE.json').exists()
        data=root/'inputs/nq';result=root/'results'/stage;result.parent.mkdir(parents=True,exist_ok=True)
        if stage=='tiptoe_nq':
            run([root/'bin/tiptoe.test','-test.run','^TestMatchedBaseline$','-test.v','-test.timeout','12h'],
                extra={'MATCHED_INPUT':str(data),'MATCHED_OUTPUT':str(result)},timeout=44000)
            assert (result/'COMPLETE.json').exists()
        else:
            result.mkdir()
            run([root/'bin/pacmann','-n','2681468','-d','192','-m','32','-k','100','-q','400',
                 '-input',data/'pacmann_documents.fvecs','-query',data/'pacmann_queries.fvecs',
                 '-output',result/'rankings.txt','-report',result/'cost_report.txt','-step','20','-parallel','3','-rtt','0'],timeout=44000)
        run([sys.executable,source/'collect_quality.py','--root',root,'--dataset','nq','--system',stage.split('_')[0],'--output',result])
    files={str(f.relative_to(source)):hashlib.sha256(f.read_bytes()).hexdigest() for f in source.iterdir() if f.is_file()}
    (job/'COMPLETE.json').write_text(json.dumps(dict(stage=stage,elapsed_s=time.time()-start,source_sha256=files,commands=commands),indent=2))


if __name__ == '__main__':
    main()
