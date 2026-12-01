import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
old = HERE.parents[2] / '20260916/pir_completion/inspire_record_cached.rs'
source = old.read_text(encoding='utf-8')
prefix = source[:source.index('pub fn run_simple_ypir_rgsw_on_params(')]
params = source[source.index('fn max_interpolate_degree('):source.index('/// Isolated InsPIRe arbitrary-byte')]
query = source[source.index('        client.generate_secret_keys();'):source.index('        let client_query_gen_wall_s')]
query = query.replace('&y_server.packing_params_set[&gamma]', '&public_pack_params')
query = query.replace('interpolate_degree', 'degree')
tail = (HERE/'actor_tail.rs').read_text(encoding='utf-8')
tail = tail.replace('        // QUERY_GENERATION_BLOCK', query)
result = prefix + params + tail
(HERE/'inspire_actor.rs').write_text(result, encoding='utf-8')
(HERE/'SOURCE_PROVENANCE.json').write_text(json.dumps(dict(
    ancestor_path=str(old), ancestor_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
    derivative_sha256=hashlib.sha256(result.encode()).hexdigest(),
    changes=['Separate fresh Unix-socket server/client processes; same parameters, query generator and crypto kernels.',
             'Actor timers, external full-field and recovered-byte correctness gate, RSS/PSS snapshots.',
             'Database-dependent setup resides only in server. Client public PackParams constructed once.'],
    validation='Build and official microgate required by queued runner before measurements.'), indent=2), encoding='utf-8')

source = (HERE/'reference_client_selected.py').read_text(encoding='utf-8')
source = source.replace("CASES = {'nq_b1_p256': ('nq', 1, 256),", "CASES = {'nq_b2_p256': ('nq', 2, 256), 'nq_b1_p256': ('nq', 1, 256),")
source = source.replace('    global RUN_ARGS\n', '    global RUN_ARGS, QUERY_INDICES\n')
source = source.replace("    ap.add_argument('--out', type=Path, required=True)", "    ap.add_argument('--query-indices', default='0,200,399')\n    ap.add_argument('--out', type=Path, required=True)")
source = source.replace('    RUN_ARGS = args\n', "    RUN_ARGS = args\n    QUERY_INDICES = list(map(int, args.query_indices.split(',')))\n    assert len(QUERY_INDICES) == 3 and len(set(QUERY_INDICES)) == 3 and all(0 <= q < 400 for q in QUERY_INDICES)\n")
source = source.replace("'--max-scratch-mib', str(args.max_scratch_mib)]", "'--max-scratch-mib', str(args.max_scratch_mib), '--query-indices', args.query_indices]")
source = source.replace('import traceback\n', 'import traceback\nfrom memory_monitor import ProcessTreeMemory\n')
source = source.replace('    with RSSMonitor() as monitor:', '    with RSSMonitor() as monitor, ProcessTreeMemory() as pss_monitor:')
source = source.replace('        observations, first_hashes = [], {}', "        sys.path.insert(0, '/encore/runs/pir_completion_0916/source')\n        from run_inspire_nq_batch import build_directory\n        public_dirs = [build_directory(4096, 384), build_directory(n=info['meta']['N'], buckets=384)]\n        observations, first_hashes = [], {}".replace("build_directory(n=", "build_directory(records="))
source = source.replace('dict(median=statistics.median(x[field] for x in observations),', 'dict(mean=statistics.mean(x[field] for x in observations), median=statistics.median(x[field] for x in observations),')
source = source.replace("            memory_scope='Fresh measurement process", "            client_tree_memory=pss_monitor.report(),\n            public_directory_payload_bytes=sum(a.nbytes for directory in public_dirs for a in directory),\n            memory_scope='Public PBC directories are resident. Crypto/network/LLM still excluded. Fresh measurement process")
source = source.replace('Excludes crypto/PIR query state, O(N) addressing directory, networking and LLM;', 'Excludes crypto/PIR query state, networking and LLM;')
(HERE/'client_matched.py').write_text(source, encoding='utf-8')
