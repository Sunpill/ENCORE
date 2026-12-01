package protocol

import (
    "encoding/binary"
    "encoding/json"
    "os"
    "path/filepath"
    "sort"
    "strconv"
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

// Whole-process CPU time in nanoseconds, summed over every thread of this process.
// CLOCK_PROCESS_CPUTIME_ID == 2. The online path of this harness is sequential, so a
// bracket around one party's call measures that party's CPU work, plus whatever Go GC
// work the runtime happens to schedule inside the bracket.
func cpuNanos() int64 {
    var ts syscall.Timespec
    _, _, errno := syscall.Syscall(syscall.SYS_CLOCK_GETTIME, 2, uintptr(unsafe.Pointer(&ts)), 0)
    if errno != 0 { panic(errno) }
    return int64(ts.Sec)*1000000000 + int64(ts.Nsec)
}

type matchedQuery struct { Cluster uint64; Embedding []int8 }
type matchedScore struct { Row uint32; Score int }

func TestMatchedBaseline(t *testing.T) {
    dir, out := os.Getenv("MATCHED_INPUT"), os.Getenv("MATCHED_OUTPUT")
    if dir == "" || out == "" { t.Skip("Explicit matched input/output required") }
    if err := os.Mkdir(out, 0755); err != nil { t.Fatal(err) }
    raw, err := os.ReadFile(filepath.Join(dir, "tiptoe_rows.u32")); if err != nil { t.Fatal(err) }
    rows := make([]uint32, len(raw)/4)
    for i := range rows { rows[i] = binary.LittleEndian.Uint32(raw[i*4:i*4+4]) }
    raw, err = os.ReadFile(filepath.Join(dir, "tiptoe_queries.json")); if err != nil { t.Fatal(err) }
    var queries []matchedQuery
    if err = json.Unmarshal(raw, &queries); err != nil { t.Fatal(err) }
    if value:=os.Getenv("MATCHED_QUERY_LIMIT"); value!="" { n,e:=strconv.Atoi(value);if e!=nil||n>len(queries){t.Fatal("invalid query limit")};queries=queries[:n] }
    dims, _ := strconv.Atoi(os.Getenv("MATCHED_DIMS"))
    bits, _ := strconv.Atoi(os.Getenv("MATCHED_BITS"))
    if dims == 0 || bits == 0 { t.Fatal("MATCHED_DIMS and MATCHED_BITS required") }
    processStartCPU := cpuNanos()
    corp := corpus.ReadMatchedBinary(filepath.Join(dir,"tiptoe_records.i8"), filepath.Join(dir,"tiptoe_bounds.json"), uint64(dims), uint64(bits))
    corpusReadCPU := cpuNanos() - processStartCPU
    server := serverInit()
    start := time.Now()
    c0 := cpuNanos()
    server.PreprocessEmbeddingsFromCorpus(corp, 500, config.MakeConfig("",false))
    setupCPU := cpuNanos() - c0
    setupSeconds := time.Since(start).Seconds()
    var hint TiptoeHint
    hintStart := time.Now()
    c0 = cpuNanos()
    server.GetHint(true, &hint)
    hintCPU := cpuNanos() - c0
    hintSeconds := time.Since(hintStart).Seconds()
    logHintSize(&hint)
    client := NewClient(false)
    clientSetupStart := time.Now()
    c0 = cpuNanos()
    client.Setup(&hint)
    clientSetupCPU := cpuNanos() - c0
    clientSetupSeconds := time.Since(clientSetupStart).Seconds()
    tokenServer := setupTestServer(&hint)
    f, err := os.OpenFile(filepath.Join(out,"queries.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644); if err != nil { t.Fatal(err) }
    defer f.Close()
    for qi, q := range queries {
        offline := time.Now()
        t0 := cpuNanos()
        ct := client.PreprocessQuery()
        t1 := cpuNanos()
        token := applyHint(tokenServer,ct)
        t2 := cpuNanos()
        client.ProcessHintApply(token)
        t3 := cpuNanos()
        offlineSeconds := time.Since(offline).Seconds()
        online := time.Now()
        o0 := cpuNanos()
        query := client.QueryEmbeddings(q.Embedding,q.Cluster)
        o1 := cpuNanos()
        var answer pir.Answer[matrix.Elem64]
        server.GetEmbeddingsAnswer(query,&answer)
        o2 := cpuNanos()
        recovered := client.ReconstructEmbeddingsWithinCluster(&answer,q.Cluster)
        n := corp.NumDocsInCluster(uint(q.Cluster))
        scores := make([]matchedScore,n)
        base := uint64(corp.ClusterToIndex(uint(q.Cluster)))/uint64(dims)
        for i:=uint64(0); i<n; i++ { scores[i]=matchedScore{rows[base+i],int(embeddings.SmoothResult(recovered[i],hint.EmbeddingsHint.Info.P()))} }
        sort.Slice(scores,func(i,j int)bool { if scores[i].Score==scores[j].Score { return scores[i].Row<scores[j].Row }; return scores[i].Score>scores[j].Score })
        if len(scores)>100 { scores=scores[:100] }
        o3 := cpuNanos()
        onlineSeconds := time.Since(online).Seconds()
        // Verify every real and padded ciphertext result outside the measured interval.
        checkAnswers(recovered,uint(q.Cluster),hint.EmbeddingsHint.Info.P(),q.Embedding,corp)
        item := map[string]interface{}{"query_index":qi,"scores":scores,"online_seconds":onlineSeconds,"token_seconds":offlineSeconds,
            "online_up_mib":utils.MessageSizeMB(*query),"online_down_mib":utils.MessageSizeMB(answer),
            "token_up_mib":utils.MessageSizeMB(*ct),"token_down_mib":utils.MessageSizeMB(token.EmbAnswer),"decrypted_scores_verified":true,
            "cpu_token_client_s":float64((t1-t0)+(t3-t2))/1e9,
            "cpu_token_server_s":float64(t2-t1)/1e9,
            "cpu_online_client_query_s":float64(o1-o0)/1e9,
            "cpu_online_server_s":float64(o2-o1)/1e9,
            "cpu_online_client_recover_rank_s":float64(o3-o2)/1e9,
            "cpu_whole_query_s":float64(o3-t0)/1e9}
        if err=json.NewEncoder(f).Encode(item);err!=nil {t.Fatal(err)}
        f.Sync()
    }
    summary:=map[string]interface{}{"queries":len(queries),"database_setup_seconds":setupSeconds,
        "server_hint_serialized_mib":utils.MessageSizeMB(hint.EmbeddingsHint),
        "client_routing_map_serialized_mib":utils.MessageSizeMB(hint.EmbeddingsIndexMap),
        "dims":dims,"bits":bits,
        "cpu_corpus_read_s":float64(corpusReadCPU)/1e9,
        "cpu_server_preprocess_s":float64(setupCPU)/1e9,
        "cpu_server_gethint_s":float64(hintCPU)/1e9,
        "wall_server_gethint_s":hintSeconds,
        "cpu_client_setup_s":float64(clientSetupCPU)/1e9,
        "wall_client_setup_s":clientSetupSeconds,
        "cpu_whole_process_at_end_s":float64(cpuNanos())/1e9,
        "cpu_clock":"CLOCK_PROCESS_CPUTIME_ID, ns, all threads of this process",
        "scope":"Actual official Tiptoe ranking and underhood token generation; in-process resident server, no WAN, no query encoding/routing, no URL/text retrieval; server hint is not client persistent storage. CPU brackets added for per-party accounting; wall-clock intervals unchanged from the published run."}
    b,err:=json.MarshalIndent(summary,"","  ");if err!=nil {t.Fatal(err)}
    if err=os.WriteFile(filepath.Join(out,"COMPLETE.json"),b,0644);err!=nil {t.Fatal(err)}
}
