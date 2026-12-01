import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time


def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    campaign,root=map(Path,sys.argv[1:3]);root.mkdir(exist_ok=False)
    repo=campaign/'baseline_artifacts/Piano-PIR-new'
    inventory=json.loads((campaign/'BASELINE_STORAGE_INVENTORY.json').read_text())
    configs=[x for x in inventory['rows'] if x['dataset'] in ['nq','hotpotqa'] and x['mapping']=='padded_cluster' and x['representation'] in ['SAQ1','SAQ2','FP32']]
    save(root/'PLAN.json',dict(configs=configs,repetitions=3,source_revision='f7107cfadc15a0ac3df20f0bc64f126bf359b702',
        scope='Official new Piano synthetic database microbenchmark at corpus padded-cluster record counts and actual fixed-capacity cluster sizes. Full setup and <=1000 verified queries each. Loopback, not a measured complete RAGtime protocol or quality evaluation.',
        modifications=['DBEntrySize rounded to 8 bytes','loopback bind','RPC cap derived from serialized chunk size; no network settings changed','log random seed'],
        client_threads=1,server_cpu_cores=2,reported_byte_scope='Official uint64 logical payload accounting; excludes protobuf/TCP framing'))
    go='/usr/local/go/bin/go'
    env=dict(os.environ,PATH='/usr/local/go/bin:'+os.environ['PATH'],GOMAXPROCS='2',GOCACHE=str(root/'go_cache'),GOMODCACHE=str(root/'go_modules'))
    all_results=[]
    for config in configs:
        tag=config['dataset']+'_'+config['representation'];entry=(config['record_bytes']+7)//8*8
        rpc_bytes=max(64*1024*1024,2*config['piano_chunk_size']*entry+1024*1024)
        assert rpc_bytes<(1<<31)
        work=root/tag;shutil.copytree(repo,work,ignore=shutil.ignore_patterns('.git'))
        util=work/'util/util.go';s=util.read_text();s,count=re.subn(r'DBEntrySize\s*=\s*8\b',f'DBEntrySize = {entry}',s);assert count==1;util.write_text(s)
        server=work/'server/server.go';s=server.read_text();assert 'net.Listen("tcp", port)' in s
        s=s.replace('net.Listen("tcp", port)','net.Listen("tcp", "127.0.0.1"+port)').replace('12 * 1024 * 1024',str(rpc_bytes));server.write_text(s)
        client=work/'client_new/client_new.go';s=client.read_text().replace('12 * 1024 * 1024',str(rpc_bytes))
        s=s.replace('seed := time.Now().UnixNano()','seed := time.Now().UnixNano()\n log.Printf("Experiment seed: %d", seed)');client.write_text(s)
        (work/'config.txt').write_text(f"{config['records']} 20260916\n")
        save(work/'ADAPTER.json',dict(entry_bytes=entry,original_record_bytes=config['record_bytes'],files={str(p.relative_to(work)):sha(p) for p in [util,server,client,work/'config.txt']}))
        for role,path in [('client','client_new/client_new.go'),('server','server/server.go')]:
            with (work/(role+'_build.log')).open('w') as log:
                p=subprocess.run(['taskset','-c','48-51',go,'build','-o',str(work/(role+'_bin')),path],cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
            assert p.returncode==0, f'{tag} {role} build failed'
        for rep in range(3):
            memory=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
            assert memory>max(160*(1<<30),3*config['piano_structural_hint_bytes']+2*config['piano_streamed_database_bytes']+4*config['piano_chunk_size']*entry+16*(1<<30)), 'Available host RAM below 160 GiB'
            repdir=work/f'rep{rep}';repdir.mkdir();shutil.copyfile(work/'config.txt',repdir/'config.txt')
            sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
            with (repdir/'server.log').open('w') as serverlog,(repdir/'client.log').open('w') as clientlog:
                p=subprocess.Popen(['taskset','-c','52-53','/usr/bin/time','-v','-o',str(repdir/'server_resources.txt'),str(work/'server_bin'),'-port',str(port)],cwd=repdir,env=env,stdout=serverlog,stderr=subprocess.STDOUT,start_new_session=True)
                start_ticks=Path(f'/proc/{p.pid}/stat').read_text().rsplit(')',1)[1].split()[19]
                save(root/'STATUS.json',dict(phase='setup_and_online',case=tag,repetition=rep,server_pid=p.pid,server_start_ticks=start_ticks,at=time.time()))
                try:
                    pclient=subprocess.Popen(['taskset','-c','48','/usr/bin/time','-v','-o',str(repdir/'client_resources.txt'),str(work/'client_bin'),'-ip','127.0.0.1:'+str(port),'-thread','1'],cwd=repdir,env=env,stdout=clientlog,stderr=subprocess.STDOUT,start_new_session=True)
                    client_ticks=Path(f'/proc/{pclient.pid}/stat').read_text().rsplit(')',1)[1].split()[19]
                    try:
                        pclient.wait(timeout=7200)
                    finally:
                        if pclient.poll() is None:
                            assert Path(f'/proc/{pclient.pid}/stat').read_text().rsplit(')',1)[1].split()[19]==client_ticks
                            os.killpg(pclient.pid,signal.SIGTERM);pclient.wait(timeout=15)
                finally:
                    if p.poll() is None:
                        assert Path(f'/proc/{p.pid}/stat').read_text().rsplit(')',1)[1].split()[19]==start_ticks
                        os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=15)
            assert pclient.returncode==0,f'{tag} repetition {rep} failed'
            output=(repdir/'client.log').read_text()
            assert 'Finish Online Phase with' in output and 'Correct value' in output
            assert not any(x in output for x in ['wrong value','No backup set available','No replacement available'])
            fields={name:re.findall(re.escape(name)+r' ([0-9.eE+-]+)',output)[-1] for name in ['Local Storage Size','Average Online Time','Average Network Latency','Average Server Time','Average Client Time','Average Find Hint Time']}
            result=dict(config=config,repetition=rep,record_bytes=entry,status='PASS',reported_fields=fields,client_log_sha256=sha(repdir/'client.log'),client_resources=(repdir/'client_resources.txt').read_text())
            save(repdir/'VERIFIED.json',result);all_results.append(result)
            save(root/'RESULTS.json',all_results)
    save(root/'COMPLETE.json',dict(status='PASS',runs=len(all_results),finished=time.time()))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        root=Path(sys.argv[2])
        if root.exists():save(root/'FAILURE.json',dict(reason=str(exc),at=time.time()))
        raise
