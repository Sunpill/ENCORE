package protocol

import (
    "encoding/binary"
    "encoding/json"
    "os"
    "path/filepath"
    "sort"
    "strconv"
    "testing"
    "time"
    "github.com/ahenzinger/tiptoe/search/corpus"
    "github.com/ahenzinger/tiptoe/search/config"
    "github.com/ahenzinger/tiptoe/search/embeddings"
    "github.com/ahenzinger/tiptoe/search/utils"
    "github.com/henrycg/simplepir/pir"
    "github.com/henrycg/simplepir/matrix"
)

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
    corp := corpus.ReadMatchedBinary(filepath.Join(dir,"tiptoe_records.i8"), filepath.Join(dir,"tiptoe_bounds.json"), 192, 5)
    server := serverInit()
    start := time.Now()
    server.PreprocessEmbeddingsFromCorpus(corp, 500, config.MakeConfig("",false))
    setupSeconds := time.Since(start).Seconds()
    var hint TiptoeHint
    server.GetHint(true, &hint)
    logHintSize(&hint)
    client := NewClient(false)
    client.Setup(&hint)
    tokenServer := setupTestServer(&hint)
    f, err := os.OpenFile(filepath.Join(out,"queries.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644); if err != nil { t.Fatal(err) }
    defer f.Close()
    for qi, q := range queries {
        offline := time.Now()
        ct := client.PreprocessQuery()
        token := applyHint(tokenServer,ct)
        client.ProcessHintApply(token)
        offlineSeconds := time.Since(offline).Seconds()
        online := time.Now()
        query := client.QueryEmbeddings(q.Embedding,q.Cluster)
        var answer pir.Answer[matrix.Elem64]
        server.GetEmbeddingsAnswer(query,&answer)
        recovered := client.ReconstructEmbeddingsWithinCluster(&answer,q.Cluster)
        n := corp.NumDocsInCluster(uint(q.Cluster))
        scores := make([]matchedScore,n)
        base := uint64(corp.ClusterToIndex(uint(q.Cluster)))/192
        for i:=uint64(0); i<n; i++ { scores[i]=matchedScore{rows[base+i],int(embeddings.SmoothResult(recovered[i],hint.EmbeddingsHint.Info.P()))} }
        sort.Slice(scores,func(i,j int)bool { if scores[i].Score==scores[j].Score { return scores[i].Row<scores[j].Row }; return scores[i].Score>scores[j].Score })
        if len(scores)>100 { scores=scores[:100] }
        onlineSeconds := time.Since(online).Seconds()
        // Verify every real and padded ciphertext result outside the measured interval.
        checkAnswers(recovered,uint(q.Cluster),hint.EmbeddingsHint.Info.P(),q.Embedding,corp)
        item := map[string]interface{}{"query_index":qi,"scores":scores,"online_seconds":onlineSeconds,"token_seconds":offlineSeconds,
            "online_up_mib":utils.MessageSizeMB(*query),"online_down_mib":utils.MessageSizeMB(answer),
            "token_up_mib":utils.MessageSizeMB(*ct),"token_down_mib":utils.MessageSizeMB(token.EmbAnswer),"decrypted_scores_verified":true}
        if err=json.NewEncoder(f).Encode(item);err!=nil {t.Fatal(err)}
        f.Sync()
    }
    summary:=map[string]interface{}{"queries":len(queries),"database_setup_seconds":setupSeconds,
        "server_hint_serialized_mib":utils.MessageSizeMB(hint.EmbeddingsHint),
        "client_routing_map_serialized_mib":utils.MessageSizeMB(hint.EmbeddingsIndexMap),
        "scope":"Actual official Tiptoe ranking and underhood token generation; in-process resident server, no WAN, no query encoding/routing, no URL/text retrieval; server hint is not client persistent storage"}
    b,err:=json.MarshalIndent(summary,"","  ");if err!=nil {t.Fatal(err)}
    if err=os.WriteFile(filepath.Join(out,"COMPLETE.json"),b,0644);err!=nil {t.Fatal(err)}
}
