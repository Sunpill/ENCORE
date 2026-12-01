"""Build inspire_actor_probe.rs from the published actor source (sha256 0db62300...).

Additions only (the server/client roles and every crypto call are untouched):
  * COURIER_MEMPROBE=1 in the server environment: after preprocessing, write MEMPROBE.json with
    the structural byte count of the retained server state, smaps_rollup and mallinfo2 before and
    after malloc_trim(0). (Step 4; never used for timing.)
  * role "batchclient": the per-bucket client code of client() split into timed sub-steps, run
    for M simulated buckets per round on T threads, against K actor servers. (Step 5.)
"""
import hashlib
import sys

src_path, out_path = sys.argv[1], sys.argv[2]
raw = open(src_path, 'rb').read()
src = raw.decode('utf-8').replace(chr(13) + chr(10), chr(10))
assert hashlib.sha256(raw).hexdigest() == '0db623003e887318c860f114d05b0f0427baf377000fd3b8f58ffae84479dd96'

HELPERS = r'''
// ---------------- probe additions: timers and memory accounting only ----------------
#[repr(C)]
struct ProbeTimespec { tv_sec: i64, tv_nsec: i64 }
#[repr(C)]
#[derive(Clone, Copy)]
struct ProbeMallinfo2 { arena: usize, ordblks: usize, smblks: usize, hblks: usize, hblkhd: usize,
    usmblks: usize, fsmblks: usize, uordblks: usize, fordblks: usize, keepcost: usize }
extern "C" {
    fn clock_gettime(clk: i32, tp: *mut ProbeTimespec) -> i32;
    fn mallinfo2() -> ProbeMallinfo2;
    fn malloc_trim(pad: usize) -> i32;
}
fn probe_clock(clk: i32) -> f64 {
    let mut t = ProbeTimespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { clock_gettime(clk, &mut t); }
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}
fn thread_cpu() -> f64 { probe_clock(3) }
fn process_cpu() -> f64 { probe_clock(2) }
fn mallinfo_json() -> serde_json::Value {
    let m = unsafe { mallinfo2() };
    serde_json::json!({"arena": m.arena, "hblkhd": m.hblkhd, "uordblks": m.uordblks, "fordblks": m.fordblks,
        "keepcost": m.keepcost, "in_use_bytes": m.uordblks + m.hblkhd})
}
fn ntt_bytes(m: &PolyMatrixNTT) -> usize { m.data.len() * 8 }
fn raw_bytes(m: &PolyMatrixRaw) -> usize { m.data.len() * 8 }
fn packparams_bytes(p: &PackParams) -> usize {
    p.tables.iter().map(|t| t.len() * 8).sum::<usize>() + p.gen_pows.len() * 8 + ntt_bytes(&p.mod_inv_poly)
        + p.monomial_ntts.iter().map(ntt_bytes).sum::<usize>() + p.neg_monomial_ntts.iter().map(ntt_bytes).sum::<usize>()
}
fn memprobe(backend: &YServer<u16>, offline: &OfflinePrecomputedValues, out: &str) {
    let db = backend.db_buf_aligned.len() * 8;
    let groups: Vec<usize> = offline.precomp_inspir_vec.iter().map(|p| raw_bytes(&p.a_hat) + ntt_bytes(&p.bold_t_condensed)
        + ntt_bytes(&p.bold_t_bar_condensed) + ntt_bytes(&p.bold_t_hat_condensed)).collect();
    let precomp: usize = groups.iter().sum();
    let k = &offline.offline_packing_keys;
    let keys: usize = [&k.w_mask, &k.v_mask, &k.w_all, &k.w_bar_all].iter()
        .map(|o| o.as_ref().map(ntt_bytes).unwrap_or(0)).sum();
    let pack: usize = backend.packing_params_set.values().map(packparams_bytes).sum::<usize>()
        + backend.half_packing_params_set.values().map(packparams_bytes).sum::<usize>();
    let cdks: usize = offline.precomp.iter().map(|(a, b, c)| ntt_bytes(a) + b.iter().map(ntt_bytes).sum::<usize>()
        + c.iter().map(|v| v.len() * 8).sum::<usize>()).sum();
    let before_smaps = memory_snapshot();
    let before_malloc = mallinfo_json();
    let t = Instant::now();
    let trimmed = unsafe { malloc_trim(0) };
    let trim_s = t.elapsed().as_secs_f64();
    let after_smaps = memory_snapshot();
    let after_malloc = mallinfo_json();
    write_json(&format!("{}/MEMPROBE.json", out), &serde_json::json!({
        "structural_bytes": {"db_interpolated_u16": db, "precomp_inspir_vec": precomp,
            "offline_packing_keys": keys, "packing_params_sets": pack, "cdks_precomp_placeholders": cdks,
            "total": db + precomp + keys + pack + cdks},
        "precomp_groups": groups.len(), "precomp_bytes_per_group": groups.first().copied().unwrap_or(0),
        "before_trim": {"smaps_rollup_kib": before_smaps, "mallinfo2": before_malloc},
        "after_trim": {"smaps_rollup_kib": after_smaps, "mallinfo2": after_malloc},
        "malloc_trim_returned": trimmed, "malloc_trim_s": trim_s,
        "scope": "Retained server state after database-dependent preprocessing, before any query."}));
}

fn batch_client(args: &Args, params: Params, degree: usize) {
    use std::sync::{Barrier, Mutex};
    assert!(args.record_file.is_none(), "Client must not receive the server database path");
    let gamma = params.poly_len;
    let db_rows = 1 << (params.db_dim_1 + params.poly_len_log2);
    let db_cols = params.instances * params.poly_len;
    let c = db_cols / gamma / degree;
    let record_limbs = (args.record_bytes * 8 + 14) / 15;
    let logical_slots = db_rows * degree;
    let sockets: Vec<String> = args.socket.split(',').map(|s| s.to_string()).collect();
    let nservers = sockets.len();
    let m = args.target_records.len();
    let round_threads: Vec<usize> = args.round_threads.clone();
    let rounds = round_threads.len();
    let maxt = *round_threads.iter().max().unwrap();
    assert!(m % nservers == 0 && rounds > 0 && maxt > 0);
    let wall0 = Instant::now();
    let cpu0 = process_cpu();
    let public_pack_params = PackParams::new(&params, gamma);
    let public_context_s = wall0.elapsed().as_secs_f64();
    let public_context_cpu_s = process_cpu() - cpu0;
    let mut streams: Vec<UnixStream> = sockets.iter().map(|s| UnixStream::connect(s).unwrap()).collect();
    let requests: Vec<Mutex<Option<(Vec<u8>, usize)>>> = (0..m).map(|_| Mutex::new(None)).collect();
    let responses: Vec<Mutex<Option<Vec<Vec<u8>>>>> = (0..m).map(|_| Mutex::new(None)).collect();
    let outputs: Vec<Mutex<Option<(Vec<u64>, Vec<u8>, serde_json::Value)>>> = (0..m).map(|_| Mutex::new(None)).collect();
    let barrier = Barrier::new(maxt + 1);
    let mut round_reports = Vec::new();
    let mut per_server_trials: Vec<Vec<serde_json::Value>> = vec![Vec::new(); nservers];
    let mut server_trial_counter = vec![0usize; nservers];
    let targets = &args.target_records;
    std::thread::scope(|s| {
        for w in 0..maxt {
            let params = &params;
            let public_pack_params = &public_pack_params;
            let requests = &requests;
            let responses = &responses;
            let outputs = &outputs;
            let barrier = &barrier;
            let round_threads = &round_threads;
            s.spawn(move || {
                for round in 0..rounds {
                    let tr = round_threads[round];
                    let my_jobs: Vec<usize> = if w < tr { (w..m).step_by(tr).collect() } else { Vec::new() };
                    let mut clients: Vec<Client> = Vec::with_capacity(my_jobs.len());
                    let mut init_t = Vec::with_capacity(my_jobs.len());
                    barrier.wait();
                    for _ in &my_jobs {
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        clients.push(Client::init(params));
                        init_t.push((w0.elapsed().as_secs_f64(), thread_cpu() - c0));
                    }
                    let mut ys = Vec::with_capacity(my_jobs.len());
                    for (idx, client) in clients.iter_mut().enumerate() {
                        let i = my_jobs[idx];
                        let target_record = targets[i];
                        let target_row = target_record % db_rows;
                        let target_sub_col = (target_record / db_rows) % degree;
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        client.generate_secret_keys();
                        let sk_reg = client.get_sk_reg();
                        let packing_keys = if gamma <= params.poly_len / 2 {
                            PackingKeys::init(public_pack_params, sk_reg, W_SEED)
                        } else {
                            PackingKeys::init_full(public_pack_params, sk_reg, W_SEED, V_SEED)
                        };
                        let keygen = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let y_client = YClient::new(client, params);
                        let mut ct_gsw_body = PolyMatrixNTT::zero(params, 1, 2 * params.t_gsw);
                        let bits_per = get_bits_per(params, params.t_gsw);
                        for j in 0..params.t_gsw {
                            let mut sigma = PolyMatrixRaw::zero(params, 1, 1);
                            let exponent = (2 * params.poly_len * target_sub_col / degree) % (2 * params.poly_len);
                            sigma.get_poly_mut(0, 0)[exponent % params.poly_len] = if exponent < params.poly_len {
                                1u64 << (bits_per * j)
                            } else {
                                params.modulus - (1u64 << (bits_per * j))
                            };
                            let sigma_ntt = sigma.ntt();
                            let ct = y_client.client().encrypt_matrix_reg(
                                &sigma_ntt,
                                &mut ChaCha20Rng::from_entropy(),
                                &mut ChaCha20Rng::from_seed(RGSW_SEEDS[2*j+1]),
                            );
                            ct_gsw_body.copy_into(&ct.submatrix(1, 0, 1, 1), 0, 2 * j + 1);
                            let prod = &y_client.client().get_sk_reg().ntt() * &sigma_ntt;
                            let ct = &y_client.client().encrypt_matrix_reg(
                                &prod,
                                &mut ChaCha20Rng::from_entropy(),
                                &mut ChaCha20Rng::from_seed(RGSW_SEEDS[2*j]),
                            );
                            ct_gsw_body.copy_into(&ct.submatrix(1, 0, 1, 1), 0, 2 * j);
                        }
                        let rgsw = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let query_row = y_client.generate_query_over_prime(SEED_0, params.db_dim_1, PackingType::InspiRING, target_row);
                        assert_eq!(query_row.len(), db_rows);
                        let query = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let packed_query_row = pack_query(params, &query_row);
                        let pack = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let (request, key_bytes) = serialize_everything(params, &mut packing_keys.clone(), packed_query_row, ct_gsw_body);
                        let serialize = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        *requests[i].lock().unwrap() = Some((request, key_bytes));
                        let t = serde_json::json!({
                            "init_wall_s": init_t[idx].0, "init_cpu_s": init_t[idx].1,
                            "keygen_wall_s": keygen.0, "keygen_cpu_s": keygen.1,
                            "rgsw_encrypt_wall_s": rgsw.0, "rgsw_encrypt_cpu_s": rgsw.1,
                            "query_encrypt_wall_s": query.0, "query_encrypt_cpu_s": query.1,
                            "pack_wall_s": pack.0, "pack_cpu_s": pack.1,
                            "serialize_wall_s": serialize.0, "serialize_cpu_s": serialize.1,
                            "worker": w});
                        ys.push((i, y_client, t));
                    }
                    barrier.wait();
                    barrier.wait();
                    for (i, y_client, mut t) in ys.into_iter() {
                        let target_record = targets[i];
                        let record_limb_offset = (target_record / logical_slots) * record_limbs;
                        let blobs = responses[i].lock().unwrap().take().unwrap();
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let results: Vec<_> = blobs.iter().map(|blob| PolyMatrixRaw::recover_how_many(
                            params, params.get_q_prime_1(), params.get_q_prime_2(), gamma, blob)).collect();
                        let recover = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let fields = results.iter().flat_map(|ct| {
                            decrypt_ct_reg_measured(y_client.client(), params, &ct.ntt(), gamma).as_slice()[..gamma].to_vec()
                        }).collect::<Vec<_>>();
                        let decrypt = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let recovered = decode_record_15(&fields[record_limb_offset..record_limb_offset+record_limbs], args.record_bytes);
                        let decode = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let o = t.as_object_mut().unwrap();
                        o.insert("recover_wall_s".into(), recover.0.into()); o.insert("recover_cpu_s".into(), recover.1.into());
                        o.insert("decrypt_wall_s".into(), decrypt.0.into()); o.insert("decrypt_cpu_s".into(), decrypt.1.into());
                        o.insert("decode_wall_s".into(), decode.0.into()); o.insert("decode_cpu_s".into(), decode.1.into());
                        *outputs[i].lock().unwrap() = Some((fields, recovered, t));
                    }
                    barrier.wait();
                }
            });
        }
        for round in 0..rounds {
            barrier.wait();
            let (g0, gc0) = (Instant::now(), process_cpu());
            barrier.wait();
            let (gen_wall, gen_cpu) = (g0.elapsed().as_secs_f64(), process_cpu() - gc0);
            let reqs: Vec<(Vec<u8>, usize)> = (0..m).map(|i| requests[i].lock().unwrap().take().unwrap()).collect();
            let mut per_server: Vec<Vec<usize>> = vec![Vec::new(); nservers];
            for i in 0..m { per_server[i % nservers].push(i); }
            let io0 = Instant::now();
            let reports: Vec<Vec<(usize, serde_json::Value, usize)>> = std::thread::scope(|s2| {
                let handles: Vec<_> = streams.iter_mut().zip(per_server.iter()).map(|(stream, idxs)| {
                    let reqs = &reqs;
                    let responses = &responses;
                    s2.spawn(move || {
                        let mut out = Vec::new();
                        for &i in idxs {
                            write_frame(stream, &reqs[i].0);
                            let mut cnt = [0u8; 8];
                            stream.read_exact(&mut cnt).unwrap();
                            let cnt = u64::from_le_bytes(cnt) as usize;
                            assert_eq!(cnt, c);
                            let blobs: Vec<Vec<u8>> = (0..cnt).map(|_| read_frame(stream)).collect();
                            let rb: usize = blobs.iter().map(|b| b.len()).sum();
                            *responses[i].lock().unwrap() = Some(blobs);
                            let report: serde_json::Value = serde_json::from_slice(&read_frame(stream)).unwrap();
                            out.push((i, report, rb));
                        }
                        out
                    })
                }).collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let io_wall = io0.elapsed().as_secs_f64();
            barrier.wait();
            let (d0, dc0) = (Instant::now(), process_cpu());
            barrier.wait();
            let (dec_wall, dec_cpu) = (d0.elapsed().as_secs_f64(), process_cpu() - dc0);
            for (k, rep) in reports.iter().enumerate() {
                for (i, report, rb) in rep {
                    let t = server_trial_counter[k];
                    server_trial_counter[k] += 1;
                    let (fields, recovered, timing) = outputs[*i].lock().unwrap().take().unwrap();
                    let folder = format!("{}/server{}", args.out, k);
                    std::fs::write(format!("{}/trial_{}.fields.u64", folder, t),
                        fields.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
                    std::fs::write(format!("{}/trial_{}.recovered.bin", folder, t), recovered).unwrap();
                    let (request, key_bytes) = &reqs[*i];
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    std::hash::Hasher::write(&mut hasher, &request[..*key_bytes]);
                    let fingerprint = std::hash::Hasher::finish(&hasher);
                    let mut row = timing.clone();
                    let o = row.as_object_mut().unwrap();
                    o.insert("trial".into(), t.into());
                    o.insert("warmup".into(), (t == 0).into());
                    o.insert("target".into(), targets[*i].into());
                    o.insert("round".into(), round.into());
                    o.insert("round_threads".into(), round_threads[round].into());
                    o.insert("job".into(), (*i).into());
                    o.insert("server".into(), report.clone());
                    o.insert("request_bytes".into(), request.len().into());
                    o.insert("key_bytes".into(), (*key_bytes).into());
                    o.insert("response_bytes".into(), (*rb).into());
                    o.insert("public_key_fingerprint64".into(), format!("{:016x}", fingerprint).into());
                    per_server_trials[k].push(row);
                }
            }
            round_reports.push(serde_json::json!({"round": round, "threads": round_threads[round],
                "gen_wall_s": gen_wall, "gen_process_cpu_s": gen_cpu, "io_wall_s": io_wall,
                "decode_wall_s": dec_wall, "decode_process_cpu_s": dec_cpu}));
            eprintln!("round {} threads {} gen {:.3}s decode {:.3}s io {:.3}s", round, round_threads[round], gen_wall, dec_wall, io_wall);
        }
    });
    for k in 0..nservers {
        write_json(&format!("{}/server{}/CLIENT.json", args.out, k), &serde_json::json!({
            "status": "COMPLETED_PENDING_EXTERNAL_PARITY", "pid": std::process::id(),
            "client_public_context_s": public_context_s, "record_count": args.record_count,
            "record_bytes": args.record_bytes, "db_rows": db_rows, "degree": degree,
            "response_limbs": c * gamma, "record_limbs": record_limbs, "trials": per_server_trials[k]}));
    }
    write_json(&format!("{}/BATCH.json", args.out), &serde_json::json!({
        "servers": nservers, "jobs_per_round": m, "round_threads": round_threads,
        "public_context_s": public_context_s, "public_context_process_cpu_s": public_context_cpu_s,
        "rounds": round_reports,
        "scope": "Per-bucket client work of client() split into timed sub-steps; GEN = all jobs' key generation, RGSW and query encryption, packing, serialization; DECODE = recovery, decryption, decoding; I/O with the servers happens between them and is not client computation."}));
}
'''

anchor = 'use std::os::unix::net::{UnixListener, UnixStream};\n'
assert src.count(anchor) == 1
src = src.replace(anchor, anchor + HELPERS)

args_anchor = '    #[clap(long)] out: String,\n}'
assert src.count(args_anchor) == 1
src = src.replace(args_anchor, '    #[clap(long)] out: String,\n'
                  '    #[clap(long, value_delimiter = \',\', default_value = "1")] round_threads: Vec<usize>,\n}')

off_anchor = '    let offline_s = offline_started.elapsed().as_secs_f64();\n'
assert src.count(off_anchor) == 1
src = src.replace(off_anchor, off_anchor +
                  '    if std::env::var("COURIER_MEMPROBE").is_ok() { memprobe(&backend, &offline, &args.out); }\n')

role_anchor = '        "client" => {'
assert src.count(role_anchor) == 1
src = src.replace(role_anchor, '        "batchclient" => {\n'
                  '            assert!(!args.target_records.is_empty());\n'
                  '            batch_client(&args, params, degree)\n'
                  '        },\n' + role_anchor)
src = src.replace('// Public deterministic PackParams cache derivative;',
                  '// PROBE COPY (parallel_setup_0925): memory probe + batch client added, crypto untouched.\n'
                  '// Public deterministic PackParams cache derivative;', 1)
open(out_path, 'wb').write(src.encode('utf-8'))
print('written', out_path, hashlib.sha256(src.encode()).hexdigest())
