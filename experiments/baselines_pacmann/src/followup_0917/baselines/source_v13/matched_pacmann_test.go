package main

import (
    "math/rand"
    "testing"
)

func TestMatchedPrivateRecordGate(t *testing.T) {
    rand.Seed(20260917)
    count, dimension, degree := 4096, 192, 32
    engine:=PIRGraphInfo{N:count,Dim:dimension,M:degree,graph:genRandomGraph(count,degree),vectors:genRandomMatrix(count,dimension)}
    engine.Preprocess()
    // The native batch API issues floor(len(ids)/partitions) queries per partition.
    ids:=make([]uint64,0,32)
    for partition:=uint64(0);partition<16;partition++ {ids=append(ids,partition*256+17,partition*256+83)}
    answers,err:=engine.PIR.Query(ids)
    if err!=nil {t.Fatal(err)}
    verified:=0
    for i,record:=range answers {
        nonzero:=false
        for _,v:=range record {if v!=0 {nonzero=true}}
        if !nonzero {t.Fatalf("record %d was not recovered",ids[i])}
        width:=engine.DBEntryByteNum/8
        want:=engine.rawDB[ids[i]*width:(ids[i]+1)*width]
        for j,v:=range record {if v!=want[j] {t.Fatalf("record %d field %d recovered incorrectly",ids[i],j)}}
        verified++
    }
    if verified!=len(ids) {t.Fatal("incomplete private record recovery")}
    t.Logf("Verified %d exact private records including vector bytes and graph neighbors",verified)
}
