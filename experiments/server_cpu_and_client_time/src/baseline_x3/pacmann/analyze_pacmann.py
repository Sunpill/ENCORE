"""Per-run and three-run summary of the corrected Pacmann runs (delivery, success, epochs, online
CPU split, per-epoch client hint work, online communication as arithmetic over issued sub-PIR
query counts). Reads pacmann/runs/*, logs/units.jsonl. usage: analyze_pacmann.py OUT.json"""
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

R = Path('/encore/runs/baseline_x3_0927')
UNITS = [json.loads(l) for l in (R / 'logs/units.jsonl').read_text().splitlines() if l.strip()]
ENDS = {u['result']['out']: u for u in UNITS if u.get('event') == 'end' and u['kind'] == 'pacmann'}


def summ(v):
    return dict(mean=st.mean(v), median=st.median(v), min=min(v), max=max(v), n=len(v))


def run(o):
    log = (o / 'run.log').read_text()
    diag = json.loads((o / 'diag.json').read_text())
    cpu = json.loads((o / 'cpu_report.json').read_text())
    cmd = json.loads((o / 'COMMAND.json').read_text())
    tv = (o / 'time_v.txt').read_text()
    m = re.search(r'DBSize: (\d+), DBEntryByteNum: (\d+), BatchSize: (\d+), PartitionNum: (\d+), PartitionSize: (\d+)', log)
    db_size, entry_bytes, batch, pnum, psize = map(int, m.groups())
    target_chunk = int(2 * math.sqrt(psize))
    chunk = 1
    while chunk < target_chunk:
        chunk *= 2
    set_size = (math.ceil(psize / chunk) + 3) // 4 * 4
    per_query_bytes = set_size * 4 + (entry_bytes // 8) * 8   # upload offsets (uint32) + download entry
    q = cpu['queries']
    issued = diag['real_issued'] + diag['dummy_issued']
    pq = cpu['per_query']
    ev = cpu['maintenance_events']
    unit = ENDS.get(str(o), {})
    succ = float(re.search(r'Success rate:\s+([0-9.]+)', log).group(1))
    return dict(
        run=o.name, cpus=cmd['cpus'], seed=int(cmd['cmd'][cmd['cmd'].index('-seed') + 1]),
        dim=cpu['dimension'], queries=q,
        requested_slots=diag['requested_slots'], delivered_slots=diag['out_served'], missing_slots=diag['out_missing'],
        overflow_slots=diag['overflow_slots'], delivery_rate=diag['out_served'] / diag['requested_slots'],
        success_rate=succ, succ_query_num=cpu['succ_query_num'], total_query_num=cpu['total_query_num'],
        err_no_hint=diag['err_no_hint'], err_chunk=diag['err_chunk'], err_exceed_max=diag['err_exceed_max'],
        err_range=diag['err_range'], err_other=diag['err_other'], max_partition_load=diag['max_partition_load'],
        epoch_preprocessing_events=1 + len(ev), refresh_events=len(ev), searches_per_epoch=cpu['searches_per_epoch'],
        online_wall_s=summ([r['wall_s'] for r in pq]),
        online_server_cpu_s=summ([r['cpu_server_s'] for r in pq]),
        online_client_cpu_s=summ([r['cpu_client_s'] for r in pq]),
        online_total_cpu_s=summ([r['cpu_total_s'] for r in pq]),
        server_pir_calls_per_search=summ([r['server_pir_calls'] for r in pq]),
        hint_initial=dict(cpu_s=cpu['cpu_prep_client_hint_s'], wall_s=cpu['wall_prep_client_hint_s']),
        hint_refresh=dict(cpu_s=summ([e['cpu_total_s'] for e in ev]) if ev else None,
                          wall_s=summ([e['wall_s'] for e in ev]) if ev else None,
                          server_cpu_s=summ([e['cpu_server_s'] for e in ev]) if ev else None),
        hint_amortized_cpu_per_search_s=(cpu['cpu_prep_client_hint_s'] + sum(e['cpu_total_s'] for e in ev)) / q,
        hint_refresh_cpu_per_search_s=(sum(e['cpu_total_s'] for e in ev) / q),
        server_db_layout_cpu_s=cpu['cpu_prep_rawdb_build_s'],
        issued_subpir_queries=issued, issued_per_search=issued / q, real_issued=diag['real_issued'],
        dummy_issued=diag['dummy_issued'], set_size=set_size, chunk_size=chunk, db_entry_bytes=entry_bytes,
        per_subpir_query_bytes=per_query_bytes,
        online_comm_per_search_KiB=issued / q * per_query_bytes / 1024,
        server_pir_calls_total=cpu['server_pir_calls_total'],
        issued_minus_server_calls=issued - cpu['server_pir_calls_total'],
        issued_answered_without_server_call_excl_errors=issued - cpu['server_pir_calls_total'] - diag['err_no_hint']
            - diag['err_chunk'] - diag['err_exceed_max'] - diag['err_range'],
        server_visible_comm_per_search_KiB=cpu['server_pir_calls_total'] / q * per_query_bytes / 1024,
        cost_report_online_comm_KB_stale=float(re.search(r'Online Communication Per Q \(KB\): ([0-9.]+)',
                                                          (o / 'cost_report.txt').read_text()).group(1)),
        peak_rss_kib=int(re.search(r'Maximum resident set size \(kbytes\): (\d+)', tv).group(1)),
        elapsed=re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)', tv).group(1),
        exit=unit.get('result', {}).get('exit'),
        contamination=unit.get('contamination'),
        rankings_sha256=__import__('hashlib').sha256((o / 'rankings.txt').read_bytes()).hexdigest())


def main():
    runs = [run(o) for o in sorted((R / 'pacmann/runs').iterdir()) if (o / 'cpu_report.json').exists()]
    Path(sys.argv[1]).write_text(json.dumps(runs, indent=1))
    for r in runs:
        c = r['contamination'] or {}
        print('%-16s cpus %-5s seed %d deliv %.4f%% succ %.5f epochs %d | wall %.4f srvCPU %.4f cliCPU %.4f | '
              'refresh %d x %.2f cs | hint/search %.4f | comm %.0f KiB | foreign max %.2f %s' % (
                  r['run'], r['cpus'], r['seed'], 100 * r['delivery_rate'], r['success_rate'],
                  r['epoch_preprocessing_events'], r['online_wall_s']['mean'], r['online_server_cpu_s']['mean'],
                  r['online_client_cpu_s']['mean'], r['refresh_events'],
                  r['hint_refresh']['cpu_s']['mean'] if r['hint_refresh']['cpu_s'] else float('nan'),
                  r['hint_amortized_cpu_per_search_s'], r['online_comm_per_search_KiB'], c.get('max', float('nan')),
                  'CLEAN' if c.get('clean') else 'CONTAMINATED'))


if __name__ == '__main__':
    main()
