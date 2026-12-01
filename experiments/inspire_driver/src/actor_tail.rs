use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};

#[derive(Parser, Debug)]
struct Args {
    #[clap(long)] role: String,
    #[clap(long)] socket: String,
    #[clap(long)] record_file: Option<String>,
    #[clap(long)] record_count: usize,
    #[clap(long)] record_bytes: usize,
    #[clap(long, value_delimiter = ',')] target_records: Vec<usize>,
    #[clap(long, default_value_t = 0)] query_count: usize,
    #[clap(long, default_value_t = 2048)] dim0: usize,
    #[clap(long, default_value_t = 1)] warmup_trials: usize,
    #[clap(long)] out: String,
}

fn write_frame(stream: &mut UnixStream, bytes: &[u8]) {
    stream.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
    stream.write_all(bytes).unwrap();
}

fn read_frame(stream: &mut UnixStream) -> Vec<u8> {
    let mut header = [0u8; 8];
    stream.read_exact(&mut header).unwrap();
    let size = u64::from_le_bytes(header) as usize;
    assert!(size <= 1 << 30);
    let mut bytes = vec![0u8; size];
    stream.read_exact(&mut bytes).unwrap();
    bytes
}

fn write_json(path: &str, value: &serde_json::Value) {
    let mut file = std::fs::OpenOptions::new().create_new(true).write(true).open(path).unwrap();
    file.write_all(&serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

fn memory_snapshot() -> serde_json::Value {
    let text = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap();
    let mut result = serde_json::Map::new();
    for line in text.lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() == 3 && fields[2] == "kB" {
            result.insert(fields[0].trim_end_matches(':').into(), fields[1].parse::<u64>().unwrap().into());
        }
    }
    serde_json::Value::Object(result)
}

fn server(args: &Args, params: Params, degree: usize) {
    let started = Instant::now();
    let raw = std::fs::read(args.record_file.as_ref().unwrap()).unwrap();
    assert_eq!(raw.len(), args.record_count * args.record_bytes);
    let rows = 1 << (params.db_dim_1 + params.poly_len_log2);
    let cols = params.instances * params.poly_len;
    let gamma = params.poly_len;
    let limbs = (args.record_bytes * 8 + 14) / 15;
    let logical_slots = rows * degree;
    let mut matrix = vec![0u16; rows * cols];
    for (rid, record) in raw.chunks_exact(args.record_bytes).enumerate() {
        let row = rid % rows;
        let sub = (rid / rows) % degree;
        let offset = (rid / logical_slots) * limbs;
        for (j, limb) in encode_record_15(record).into_iter().enumerate() {
            let position = offset + j;
            let col = (position / gamma) * degree * gamma + sub * gamma + position % gamma;
            matrix[col * rows + row] = limb;
        }
    }
    let matrix_s = started.elapsed().as_secs_f64();
    let context_started = Instant::now();
    let backend = YServer::<u16>::new_rgswpir(&params, &matrix, degree);
    let context_s = context_started.elapsed().as_secs_f64();
    drop(matrix);
    drop(raw);
    let offline_started = Instant::now();
    let offline = backend.perform_offline_precomputation_simplepir(gamma, None, false);
    let offline_s = offline_started.elapsed().as_secs_f64();
    let listener = UnixListener::bind(&args.socket).unwrap();
    write_json(&format!("{}/READY.json", args.out), &serde_json::json!({
        "pid": std::process::id(), "matrix_s": matrix_s, "server_context_s": context_s,
        "database_dependent_offline_s": offline_s, "memory_kib": memory_snapshot(),
        "scope": "This bucket only is resident. No database-dependent state is sent to the client."
    }));
    let (mut stream, _) = listener.accept().unwrap();
    let mut reports = Vec::new();
    for trial in 0..args.query_count + args.warmup_trials {
        let request = read_frame(&mut stream);
        let start = Instant::now();
        let (mut keys, query, gsw) = deserialize_everything(&params, request, &backend.packing_params_set[&gamma]);
        let request_deserialize_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let response = backend.perform_online_computation_simplepir_and_rgsw(
            degree, query.as_slice(), gsw, &offline, &mut keys, None);
        let evaluate_and_response_encode_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        stream.write_all(&(response.len() as u64).to_le_bytes()).unwrap();
        for blob in &response { write_frame(&mut stream, blob); }
        let response_write_s = start.elapsed().as_secs_f64();
        let report = serde_json::json!({"trial": trial,
            "server_request_deserialize_s": request_deserialize_s,
            "server_evaluate_and_response_encode_s": evaluate_and_response_encode_s,
            "server_response_write_s": response_write_s,
            "response_bytes": response.iter().map(|v| v.len()).sum::<usize>()});
        write_frame(&mut stream, &serde_json::to_vec(&report).unwrap());
        reports.push(report);
    }
    write_json(&format!("{}/SERVER.json", args.out), &serde_json::json!({
        "status": "COMPLETED_PENDING_EXTERNAL_PARITY", "trials": reports,
        "memory_kib": memory_snapshot(), "server_public_params_cached": true,
        "scope": "Database-dependent preprocessing excluded from every online timer; local Unix socket transport, no WAN."
    }));
}

fn client(args: &Args, params: Params, degree: usize) {
    assert!(args.record_file.is_none(), "Client must not receive the server database path");
    let gamma = params.poly_len;
    let db_rows = 1 << (params.db_dim_1 + params.poly_len_log2);
    let db_cols = params.instances * params.poly_len;
    let c = db_cols / gamma / degree;
    let record_limbs = (args.record_bytes * 8 + 14) / 15;
    let logical_slots = db_rows * degree;
    let packing_type = PackingType::InspiRING;
    let public_start = Instant::now();
    let public_pack_params = PackParams::new(&params, gamma);
    let public_context_s = public_start.elapsed().as_secs_f64();
    let public_memory = memory_snapshot();
    let mut stream = UnixStream::connect(&args.socket).unwrap();
    let mut reports = Vec::new();
    for trial in 0..args.target_records.len() + args.warmup_trials {
        let warmup = trial < args.warmup_trials;
        let target_record = args.target_records[if warmup { 0 } else { trial - args.warmup_trials }];
        let target_row = target_record % db_rows;
        let target_sub_col = (target_record / db_rows) % degree;
        let record_limb_offset = (target_record / logical_slots) * record_limbs;
        let online = Instant::now();
        let start = Instant::now();
        let mut client = Client::init(&params);
        let client_init_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        // QUERY_GENERATION_BLOCK
        let query_generate_with_fresh_keys_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let (request, key_bytes) = serialize_everything(&params, &mut packing_keys.clone(), packed_query_row, ct_gsw_body);
        let request_serialize_s = start.elapsed().as_secs_f64();
        let request_bytes = request.len();
        let io = Instant::now();
        write_frame(&mut stream, &request);
        let mut count = [0u8; 8];
        stream.read_exact(&mut count).unwrap();
        let count = u64::from_le_bytes(count) as usize;
        assert_eq!(count, c);
        let responses: Vec<_> = (0..count).map(|_| read_frame(&mut stream)).collect();
        let request_write_until_response_received_s = io.elapsed().as_secs_f64();
        let start = Instant::now();
        let results: Vec<_> = responses.iter().map(|blob| PolyMatrixRaw::recover_how_many(
            &params, params.get_q_prime_1(), params.get_q_prime_2(), gamma, blob)).collect();
        let response_recover_ciphertext_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let fields = results.iter().flat_map(|ct| {
            decrypt_ct_reg_measured(y_client.client(), &params, &ct.ntt(), gamma).as_slice()[..gamma].to_vec()
        }).collect::<Vec<_>>();
        let decrypt_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let recovered = decode_record_15(&fields[record_limb_offset..record_limb_offset+record_limbs], args.record_bytes);
        let bytes_decode_s = start.elapsed().as_secs_f64();
        let warm_bucket_wall_s = online.elapsed().as_secs_f64();
        // Server diagnostics and correctness output are outside the online interval.
        let server_report: serde_json::Value = serde_json::from_slice(&read_frame(&mut stream)).unwrap();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hasher::write(&mut hasher, &request[..key_bytes]);
        let fingerprint = std::hash::Hasher::finish(&hasher);
        std::fs::write(format!("{}/trial_{}.fields.u64", args.out, trial),
            fields.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        std::fs::write(format!("{}/trial_{}.recovered.bin", args.out, trial), recovered).unwrap();
        reports.push(serde_json::json!({"trial": trial, "warmup": warmup, "target": target_record,
            "client_init_s": client_init_s, "client_query_generate_with_fresh_keys_s": query_generate_with_fresh_keys_s,
            "client_request_serialize_s": request_serialize_s,
            "client_request_write_until_response_received_s": request_write_until_response_received_s,
            "client_response_recover_ciphertext_s": response_recover_ciphertext_s,
            "client_decrypt_s": decrypt_s, "client_bytes_decode_s": bytes_decode_s,
            "warm_single_bucket_wall_s": warm_bucket_wall_s, "server": server_report,
            "request_bytes": request_bytes, "key_bytes": key_bytes,
            "response_bytes": responses.iter().map(|v| v.len()).sum::<usize>(),
            "public_key_fingerprint64": format!("{:016x}", fingerprint),
            "after_response_memory_kib": memory_snapshot()}));
    }
    write_json(&format!("{}/CLIENT.json", args.out), &serde_json::json!({
        "status": "COMPLETED_PENDING_EXTERNAL_PARITY", "pid": std::process::id(),
        "client_public_context_s": public_context_s, "public_context_memory_kib": public_memory,
        "record_count": args.record_count, "record_bytes": args.record_bytes,
        "db_rows": db_rows, "degree": degree, "response_limbs": c * gamma,
        "record_limbs": record_limbs, "trials": reports,
        "scope": "Fresh keys per query. Isolated client process never reads server database. One resident server bucket, not a full PBC search. Unix socket, no WAN. Snapshot/file-output/validation excluded from online interval."
    }));
}

fn main() {
    let args = Args::parse();
    env_logger::init();
    record_codec_selftest();
    assert!(args.record_count > 0 && args.record_bytes > 0);
    assert!(args.target_records.iter().all(|&x| x < args.record_count));
    assert!(args.warmup_trials <= 1 && args.dim0 >= 2048 && args.dim0.is_power_of_two());
    let limbs = (args.record_bytes * 8 + 14) / 15;
    let (params, degree, _) = params_rgswpir_given_input_size_and_dim0(args.record_count, limbs * 16, args.dim0);
    match args.role.as_str() {
        "server" => {
            assert!(args.target_records.is_empty() && args.query_count > 0);
            server(&args, params, degree)
        },
        "client" => {
            assert!(!args.target_records.is_empty());
            client(&args, params, degree)
        },
        _ => panic!("Role must be server or client"),
    }
}
