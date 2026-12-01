import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / '20260916/eval_alignment'))
from remote_io import remote
from reanalyze import bootstrap

BASE = '/encore/runs/followup_0917'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = remote('''import json,pathlib,time
b=pathlib.Path("''' + BASE + '''")
owners=json.loads((b/'quality_parallel_queries/OWNERS.json').read_text())
result={'observed_epoch':time.time(),'datasets':{}}
for name,owner in owners.items():
 p=pathlib.Path(owner['output'])
 result['datasets'][name]={'output':str(p),'complete':(p/'COMPLETE.json').exists(),'owner':owner}
 if (p/'COMPLETE.json').exists():result['datasets'][name]['summary']=json.loads((p/'COMPLETE.json').read_text())
print(json.dumps(result))''')
    (HERE / 'NEW_QUERY_COMPLETION_SNAPSHOT.json').write_text(json.dumps(source, indent=2))
    for dataset, state in source['datasets'].items():
        if not state['complete']:
            continue
        out = HERE / 'completed_new_queries' / dataset
        out.mkdir(parents=True, exist_ok=True)
        names = ['COMPLETE.json', 'IDENTITY.json', 'FROZEN_DECISION.json', 'FP32_DEV_SELECTION.json',
                 'prepared/ENCODER_GATE.json', 'prepared/CANDIDATE_GATE.json', 'prepared/prepared.done.json',
                 'development/query_ids.json', 'test/query_ids.json']
        for stage in ['FP32_DEVELOPMENT', 'BIT_DEVELOPMENT', 'TEST']:
            names += [stage + '/' + name for name in ['VERIFIED.json', 'results.json', 'model_metadata.json']]
        files = []
        for name in names:
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                partial = target.with_suffix(target.suffix + '.partial')
                subprocess.run(['scp', '-q', '-l', '32768', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                                '-o', 'StrictHostKeyChecking=yes', 'USER@SERVER:' + state['output'] + '/' + name,
                                str(partial)], check=True, timeout=60)
                partial.replace(target)
            files.append(dict(source=state['output'] + '/' + name, local=str(target), sha256=digest(target)))
        complete = json.loads((out / 'COMPLETE.json').read_text())
        assert complete == state['summary'] and complete['status'] == 'PASS'
        assert digest(out / 'TEST/VERIFIED.json') == complete['test_verified_sha256']
        decision = json.loads((out / 'FROZEN_DECISION.json').read_text())
        assert decision == complete['decision'] and decision['frozen_before_test_scoring']
        assert digest(out / 'test/query_ids.json') == decision['test_query_ids_sha256']
        assert digest(out / 'FP32_DEV_SELECTION.json') == decision['FP32_development_selection_sha256']
        assert digest(out / 'BIT_DEVELOPMENT/results.json') == decision['bit_development_results_sha256']
        dev_ids = json.loads((out / 'development/query_ids.json').read_text())
        test_ids = json.loads((out / 'test/query_ids.json').read_text())
        frozen = json.loads((HERE / 'FROZEN_QUERY_SETS.json').read_text())[dataset]
        assert dev_ids == frozen['development'] and test_ids == frozen['test']
        assert len(dev_ids) == len(test_ids) == 200 and not set(dev_ids).intersection(test_ids)
        original_ids = json.loads((HERE / 'source' / dataset / 'A1/results.json').read_text())['qids']
        assert not set(dev_ids + test_ids).intersection(original_ids)
        for stage in ['FP32_DEVELOPMENT', 'BIT_DEVELOPMENT', 'TEST']:
            proof = json.loads((out / stage / 'VERIFIED.json').read_text())
            assert proof['status'] == 'PASS' and digest(out / stage / 'results.json') == proof['results_sha256']
        results = json.loads((out / 'TEST/results.json').read_text())
        assert results['qids'] == test_ids
        assert decision['frozen_time'] <= results['started']
        selector = 'exact_fp32' if decision['bit'] == 32 else 'saq_b' + str(decision['bit'])
        selected = next(x for x in results['results'] if x['selector'] == selector and x['p'] == decision['p'] and x['R'] == decision['R'])
        reference = next(x for x in results['results'] if x['selector'] == 'exact_fp32' and x['p'] == 512 and x['R'] == 256)
        matched = next(x for x in results['results'] if x['selector'] == 'exact_fp32' and x['p'] == decision['p'] and x['R'] == decision['R'])
        contrasts, arrays = [], []
        for label, other in [('FP32_p512_R256', reference), ('FP32_matched_p_R', matched)]:
            for metric in ['mrr_at10', 'ndcg_at10', 'qrels_candidate_recall']:
                delta = np.array([selected['per_query'][q][metric] - other['per_query'][q][metric] for q in test_ids])
                arrays.append(delta)
                contrasts.append(dict(reference=label, metric=metric, delta_pp=float(100 * delta.mean())))
        limits = bootstrap(arrays, 20260917400)
        for row, interval in zip(contrasts, limits):
            row['ci_low_pp'], row['ci_high_pp'] = (100 * interval).tolist()
        means = [dict(selector=x['selector'], p=x['p'], R=x['R'], **x['means']) for x in results['results']]
        with (out / 'TEST_MEANS.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(means[0])); writer.writeheader(); writer.writerows(means)
        report = dict(status='PASS', decision=decision, selected_test_metrics=selected['means'],
                      contrasts=contrasts, bootstrap_repeats=10000, test_queries=200,
                      CI_scope='Nominal unadjusted 95% paired percentile intervals; no equivalence claim',
                      latency_scope='Quality selection validation only. Existing p256/R256 cold PIR measurements belong only to that configuration, not to this development-selected operating point. No selected-point PIR latency was measured or inferred here.',
                      query_scope=frozen['scope'], files=files)
        (out / 'COLLECTED_ANALYSIS.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(dict(dataset=dataset, status='PASS', decision=decision, contrasts=contrasts)))
    print(json.dumps({name: x['complete'] for name, x in source['datasets'].items()}))


if __name__ == '__main__':
    main()
