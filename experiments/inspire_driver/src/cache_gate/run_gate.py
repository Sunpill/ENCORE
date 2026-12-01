import sys,os,json,time,resource,subprocess,hashlib,importlib.util
from pathlib import Path
os.sched_setaffinity(0,set(range(8)))
root=Path(__file__).parent
old=Path('/encore/runs/followon_measuredgates_0916')
sys.path.insert(0,str(old))
import run_inspire_nq_batch as oldrun
import numpy as np
manifest=oldrun.read(oldrun.MANIFEST)
os.environ['RAYON_NUM_THREADS']='8'
results=[]
for stage,targets,warmups in [('cluster',[0],0),('text',[0,10638,21276],1)]:
 folder=root/stage;folder.mkdir()
 meta=manifest['stores'][stage]
 dirs=oldrun.build_directory(meta['records'],384)
 cap=max(map(len,dirs));bucket=max(range(384),key=lambda b:len(dirs[b]));ids=dirs[bucket]
 store=np.memmap(meta['path'],dtype=np.uint8,mode='r',shape=(meta['records'],meta['record_bytes']))
 raw=np.asarray(store[ids]).tobytes();(folder/'input.bin').write_bytes(raw)
 command=['/usr/bin/time','-v','-o',str(folder/'resources.txt'),str(root/'inspire_record_cached'),'--record-file',str(folder/'input.bin'),'--record-bytes',str(meta['record_bytes']),'--target-records',','.join(map(str,targets)),'--warmup-trials',str(warmups),'--out-report-json',str(folder/'measurement.json'),'--out-parity-json',str(folder/'parity.json'),'--out-recovered-file',str(folder/'recovered.bin')]
 def limits():
  resource.setrlimit(resource.RLIMIT_AS,(40<<30,40<<30));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 started=time.time()
 with (folder/'gate.log').open('wb') as log:
  done=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits,timeout=600)
 assert done.returncode==0,(stage,done.returncode)
 parity=json.loads((folder/'parity.json').read_text())
 expected=b''.join(raw[t*meta['record_bytes']:(t+1)*meta['record_bytes']] for t in targets)
 assert (folder/'recovered.bin').read_bytes()==expected
 assert len(parity['trials'])==len(targets)+warmups
 assert sum(not t['warmup'] for t in parity['trials'])==len(targets)
 assert len(set(t['public_key_fingerprint64'] for t in parity['trials']))==len(parity['trials'])
 result=dict(stage=stage,bucket=bucket,targets=targets,warmups=warmups,status='PASS',wall_s=time.time()-started,parity=parity)
 results.append(result);(folder/'VERIFIED.json').write_text(json.dumps(result,indent=2))
(root/'COMPLETE.json').write_text(json.dumps(dict(status='PASS',results=results),indent=2))
