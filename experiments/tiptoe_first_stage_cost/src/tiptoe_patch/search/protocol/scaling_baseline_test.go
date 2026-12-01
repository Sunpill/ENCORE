package protocol

// Core-count scaling of Tiptoe's per-search steps. Same inputs, same server/client/token setup
// and the same six per-search calls as TestMatchedBaseline (matched_baseline_test.go); only the
// driver differs: after one database preprocessing the process runs a sequence of phases, each
// on a different CPU set. A phase is commanded by SCALING_CTRL/cmd_NNN.json; the harness sets the
// affinity of every thread of the process, sets GOMAXPROCS, checks that every thread carries the
// new mask, and times each call separately (wall clock and whole-process CPU). The calls run one
// after another, so a CPU bracket around one call measures that call (plus Go GC in the bracket).

import (
    "encoding/binary"
    "encoding/json"
    "fmt"
    "os"
    "path/filepath"
    "runtime"
    "sort"
    "strconv"
    "strings"
    "syscall"
    "testing"
    "time"
    "unsafe"
    "github.com/ahenzinger/tiptoe/search/corpus"
    "github.com/ahenzinger/tiptoe/search/config"
    "github.com/ahenzinger/tiptoe/search/embeddings"
    "github.com/ahenzinger/tiptoe/search/utils"
    "github.com/henrycg/simplepir/pir"
    "github.com/henrycg/simplepir/matrix"
)

type scalingCmd struct {
    Name       string `json:"name"`
    Cpus       []int  `json:"cpus"`
    Gomaxprocs int    `json:"gomaxprocs"`
    Warmup     []int  `json:"warmup"`
    Queries    []int  `json:"queries"`
    Exit       bool   `json:"exit"`
}

func parseCpuList(s string) map[int]bool {
    out := map[int]bool{}
    for _, part := range strings.Split(strings.TrimSpace(s), ",") {
        if part == "" { continue }
        ab := strings.SplitN(part, "-", 2)
        a, _ := strconv.Atoi(ab[0])
        b := a
        if len(ab) == 2 { b, _ = strconv.Atoi(ab[1]) }
        for c := a; c <= b; c++ { out[c] = true }
    }
    return out
}

// Every thread's Cpus_allowed_list, as a histogram, and whether all equal the wanted set.
func threadMasks(want []int) (map[string]int, int, bool) {
    wantSet := map[int]bool{}
    for _, c := range want { wantSet[c] = true }
    ents, err := os.ReadDir("/proc/self/task")
    if err != nil { panic(err) }
    hist := map[string]int{}
    ok := true
    for _, e := range ents {
        b, err := os.ReadFile("/proc/self/task/" + e.Name() + "/status")
        if err != nil { continue }
        for _, line := range strings.Split(string(b), "\n") {
            if !strings.HasPrefix(line, "Cpus_allowed_list:") { continue }
            v := strings.TrimSpace(strings.TrimPrefix(line, "Cpus_allowed_list:"))
            hist[v]++
            got := parseCpuList(v)
            if len(got) != len(wantSet) { ok = false }
            for c := range got { if !wantSet[c] { ok = false } }
        }
    }
    return hist, len(ents), ok
}

func setAffinityAllThreads(cpus []int) {
    var mask [2]uint64
    for _, c := range cpus { mask[c/64] |= 1 << uint(c%64) }
    for pass := 0; pass < 3; pass++ {
        ents, err := os.ReadDir("/proc/self/task")
        if err != nil { panic(err) }
        for _, e := range ents {
            tid, _ := strconv.Atoi(e.Name())
            _, _, errno := syscall.RawSyscall(syscall.SYS_SCHED_SETAFFINITY, uintptr(tid), 16, uintptr(unsafe.Pointer(&mask[0])))
            if errno != 0 && errno != syscall.ESRCH { panic(errno) }
        }
        time.Sleep(50 * time.Millisecond)
    }
}

func writeJSON(path string, v interface{}) {
    b, err := json.MarshalIndent(v, "", "  ")
    if err != nil { panic(err) }
    tmp := path + ".tmp"
    if err := os.WriteFile(tmp, b, 0644); err != nil { panic(err) }
    if err := os.Rename(tmp, path); err != nil { panic(err) }
}

func TestScalingBaseline(t *testing.T) {
    dir, out, ctrl := os.Getenv("MATCHED_INPUT"), os.Getenv("MATCHED_OUTPUT"), os.Getenv("SCALING_CTRL")
    if dir == "" || out == "" || ctrl == "" { t.Skip("MATCHED_INPUT, MATCHED_OUTPUT and SCALING_CTRL required") }
    if err := os.Mkdir(out, 0755); err != nil { t.Fatal(err) }
    raw, err := os.ReadFile(filepath.Join(dir, "tiptoe_rows.u32")); if err != nil { t.Fatal(err) }
    rows := make([]uint32, len(raw)/4)
    for i := range rows { rows[i] = binary.LittleEndian.Uint32(raw[i*4:i*4+4]) }
    raw, err = os.ReadFile(filepath.Join(dir, "tiptoe_queries.json")); if err != nil { t.Fatal(err) }
    var queries []matchedQuery
    if err = json.Unmarshal(raw, &queries); err != nil { t.Fatal(err) }
    dims, _ := strconv.Atoi(os.Getenv("MATCHED_DIMS"))
    bits, _ := strconv.Atoi(os.Getenv("MATCHED_BITS"))
    if dims == 0 || bits == 0 { t.Fatal("MATCHED_DIMS and MATCHED_BITS required") }

    corp := corpus.ReadMatchedBinary(filepath.Join(dir,"tiptoe_records.i8"), filepath.Join(dir,"tiptoe_bounds.json"), uint64(dims), uint64(bits))
    server := serverInit()
    start := time.Now()
    c0 := cpuNanos()
    server.PreprocessEmbeddingsFromCorpus(corp, 500, config.MakeConfig("",false))
    setupCPU := cpuNanos() - c0
    setupSeconds := time.Since(start).Seconds()
    var hint TiptoeHint
    server.GetHint(true, &hint)
    client := NewClient(false)
    client.Setup(&hint)
    tokenServer := setupTestServer(&hint)
    writeJSON(filepath.Join(out, "READY.json"), map[string]interface{}{
        "pid": os.Getpid(), "queries_available": len(queries), "dims": dims, "bits": bits,
        "database_setup_seconds": setupSeconds, "cpu_server_preprocess_s": float64(setupCPU)/1e9,
        "server_hint_serialized_mib": utils.MessageSizeMB(hint.EmbeddingsHint),
        "scope": "Setup identical to TestMatchedBaseline; not timed as a phase."})

    for n := 0; ; n++ {
        cmdPath := filepath.Join(ctrl, fmt.Sprintf("cmd_%03d.json", n))
        var cmd scalingCmd
        for {
            b, err := os.ReadFile(cmdPath)
            if err == nil {
                if err := json.Unmarshal(b, &cmd); err != nil { t.Fatal(err) }
                break
            }
            time.Sleep(500 * time.Millisecond)
        }
        if cmd.Exit { break }
        setAffinityAllThreads(cmd.Cpus)
        prev := runtime.GOMAXPROCS(cmd.Gomaxprocs)
        hist0, nthreads0, ok0 := threadMasks(cmd.Cpus)
        writeJSON(filepath.Join(out, fmt.Sprintf("ack_%03d.json", n)), map[string]interface{}{
            "cmd": cmd, "gomaxprocs_before": prev, "gomaxprocs": runtime.GOMAXPROCS(0),
            "threads": nthreads0, "masks": hist0, "all_threads_on_cpus": ok0, "t": float64(time.Now().UnixNano())/1e9})
        f, err := os.OpenFile(filepath.Join(out, fmt.Sprintf("phase_%03d.jsonl", n)), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
        if err != nil { t.Fatal(err) }
        tPhase0 := float64(time.Now().UnixNano())/1e9
        allOK := ok0
        run := func(qi int, warmup bool) {
            q := queries[qi]
            tq := float64(time.Now().UnixNano())/1e9
            w0 := time.Now(); k0 := cpuNanos()
            ct := client.PreprocessQuery()
            k1 := cpuNanos(); w1 := time.Now()
            token := applyHint(tokenServer, ct)
            k2 := cpuNanos(); w2 := time.Now()
            client.ProcessHintApply(token)
            k3 := cpuNanos(); w3 := time.Now()
            query := client.QueryEmbeddings(q.Embedding, q.Cluster)
            k4 := cpuNanos(); w4 := time.Now()
            var answer pir.Answer[matrix.Elem64]
            server.GetEmbeddingsAnswer(query, &answer)
            k5 := cpuNanos(); w5 := time.Now()
            recovered := client.ReconstructEmbeddingsWithinCluster(&answer, q.Cluster)
            nd := corp.NumDocsInCluster(uint(q.Cluster))
            scores := make([]matchedScore, nd)
            base := uint64(corp.ClusterToIndex(uint(q.Cluster)))/uint64(dims)
            for i := uint64(0); i < nd; i++ { scores[i] = matchedScore{rows[base+i], int(embeddings.SmoothResult(recovered[i], hint.EmbeddingsHint.Info.P()))} }
            sort.Slice(scores, func(i, j int) bool { if scores[i].Score == scores[j].Score { return scores[i].Row < scores[j].Row }; return scores[i].Score > scores[j].Score })
            if len(scores) > 100 { scores = scores[:100] }
            k6 := cpuNanos(); w6 := time.Now()
            // Outside every timed interval: exact-answer check and the thread-mask check.
            checkAnswers(recovered, uint(q.Cluster), hint.EmbeddingsHint.Info.P(), q.Embedding, corp)
            _, nth, ok := threadMasks(cmd.Cpus)
            if !ok { allOK = false }
            item := map[string]interface{}{"phase": cmd.Name, "query_index": qi, "warmup": warmup, "t_start": tq,
                "threads": nth, "all_threads_on_cpus": ok, "decrypted_scores_verified": true, "scores": scores,
                "wall_client_token_prepare_s": w1.Sub(w0).Seconds(), "cpu_client_token_prepare_s": float64(k1-k0)/1e9,
                "wall_server_hint_token_s": w2.Sub(w1).Seconds(), "cpu_server_hint_token_s": float64(k2-k1)/1e9,
                "wall_client_token_apply_s": w3.Sub(w2).Seconds(), "cpu_client_token_apply_s": float64(k3-k2)/1e9,
                "wall_client_query_s": w4.Sub(w3).Seconds(), "cpu_client_query_s": float64(k4-k3)/1e9,
                "wall_server_ranking_s": w5.Sub(w4).Seconds(), "cpu_server_ranking_s": float64(k5-k4)/1e9,
                "wall_client_recover_rank_s": w6.Sub(w5).Seconds(), "cpu_client_recover_rank_s": float64(k6-k5)/1e9,
                "token_up_mib": utils.MessageSizeMB(*ct), "token_down_mib": utils.MessageSizeMB(token.EmbAnswer),
                "online_up_mib": utils.MessageSizeMB(*query), "online_down_mib": utils.MessageSizeMB(answer)}
            if err := json.NewEncoder(f).Encode(item); err != nil { t.Fatal(err) }
            f.Sync()
        }
        for _, qi := range cmd.Warmup { run(qi, true) }
        for _, qi := range cmd.Queries { run(qi, false) }
        f.Close()
        hist1, nthreads1, ok1 := threadMasks(cmd.Cpus)
        writeJSON(filepath.Join(out, fmt.Sprintf("done_%03d.json", n)), map[string]interface{}{
            "cmd": cmd, "t_start": tPhase0, "t_end": float64(time.Now().UnixNano())/1e9,
            "threads_end": nthreads1, "masks_end": hist1, "all_threads_on_cpus_throughout": allOK && ok1})
    }
}
