import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time


def main():
    root,out=map(Path,sys.argv[1:3]);out.mkdir(exist_ok=False)
    deadline=time.time()+3*86400
    while not (root/'COMPLETE.json').exists():
        if (root/'FAILURE.json').exists() or time.time()>deadline:raise RuntimeError('Piano run failed or deadline exceeded')
        time.sleep(30)
    complete=json.loads((root/'COMPLETE.json').read_text());assert complete['status']=='PASS' and complete['runs']==18
    results=json.loads((root/'RESULTS.json').read_text());assert len(results)==18
    rows=[]
    for result in results:
        config=result['config'];n=config.get('records',config['N']);entry=result['record_bytes']
        tag=config['dataset']+'_'+config['representation'];path=root/tag/('rep'+str(result['repetition']))
        raw=(path/'client.log').read_bytes();assert hashlib.sha256(raw).hexdigest()==result['client_log_sha256']
        log=raw.decode()
        def number(pattern):
            values=re.findall(pattern,log);assert values and len(set(map(float,values)))==1,pattern
            return float(values[0])
        target=int(2*math.sqrt(n));chunk=1
        while chunk<target:chunk*=2
        sets=((n+chunk-1)//chunk+3)//4*4
        epoch=int(math.sqrt(n)*math.log(n));primary=math.ceil(41*math.log(2)+math.log(epoch))*chunk
        backup=3*(epoch//sets)*sets
        hint=primary*(entry+24)+2*backup*(entry+8)
        logged_primary,logged_backup=map(int,re.findall(r'store (\d+) local sets, (\d+) backup sets/replacement pairs',log)[0])
        assert (logged_primary,logged_backup)==(primary,backup)
        assert number(r'Local Storage Size ([0-9.eE+-]+) MB')*(1<<20)==hint
        assert number(r'Per query upload cost ([0-9.eE+-]+) kb')*1024==sets*8
        assert number(r'Per query download cost ([0-9.eE+-]+) kb')*1024==entry
        queries=int(number(r'Finish Online Phase with (\d+) queries'));assert queries==min(epoch,1000)
        fields={k:float(v) for k,v in result['reported_fields'].items()}
        assert all(math.isfinite(v) and v>=0 for v in fields.values())
        assert abs(fields['Average Online Time']-sum(fields[k] for k in ['Average Network Latency','Average Server Time','Average Client Time']))<1e-9
        def rss(role):
            text=(path/(role+'_resources.txt')).read_text()
            values=re.findall(r'Maximum resident set size \(kbytes\): (\d+)',text)
            if not values:
                assert role=='server','Required client RSS missing'
                return None
            assert len(values)==1
            return int(values[0])*1024
        rows.append(dict(dataset=config['dataset'],representation=config['representation'],repetition=result['repetition'],
            N=n,entry_bytes=entry,epoch_queries=epoch,measured_queries=queries,
            hint_bytes=hint,group_header_bytes=sets*88,streamed_db_bytes=chunk*sets*entry,
            setup_milliseconds=number(r'Setup Phase took ([0-9.eE+-]+) ms'),
            online_milliseconds=fields['Average Online Time'],client_milliseconds=fields['Average Client Time'],
            server_milliseconds=fields['Average Server Time'],network_and_rpc_milliseconds=fields['Average Network Latency'],
            query_logical_bytes=sets*8,response_logical_bytes=entry,client_peak_rss_bytes=rss('client'),server_peak_rss_bytes=rss('server')))
    with (out/'measurements.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report=dict(status='PASS',rows=rows,source_results_sha256=hashlib.sha256((root/'RESULTS.json').read_bytes()).hexdigest(),
        scope='Separate official Piano client/server processes, loopback, synthetic records at real corpus counts/layout sizes. Whole-client peak RSS is measured separately from calculated persistent hints. Server RSS is unavailable when its time wrapper was terminated with the owned server process group; null is not zero. Server computation uses official response timers. Logical uint64 payload excludes protobuf/TCP framing. Epoch amortization assumes Q queries although only 1000 are sampled; cold setup reported separately.',finished=time.time())
    (out/'VERIFIED.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        out=Path(sys.argv[2])
        if out.exists():(out/'FAILURE.json').write_text(json.dumps(dict(reason=str(exc),at=time.time()),indent=2))
        raise
