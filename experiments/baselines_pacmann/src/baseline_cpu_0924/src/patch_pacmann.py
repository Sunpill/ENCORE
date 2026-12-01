import sys, pathlib
root = pathlib.Path(sys.argv[1])

# --- 1. pianopir server brackets -------------------------------------------------
p = root / 'pianopir/pir.go'
s = p.read_text()
for sig in ['func (s *PianoPIRServer) PrivateQuery(offsets []uint32) ([]uint64, error) {',
            'func (s *PianoPIRServer) NonePrivateQuery(idx uint64) ([]uint64, error) {']:
    assert s.count(sig) == 1, sig
    s = s.replace(sig, sig + '\n\t__c0 := CPUNanos()\n\tdefer func() { addServerCPU(CPUNanos() - __c0) }()')
p.write_text(s)

# --- 2. private-search.go --------------------------------------------------------
p = root / 'private-search.go'
s = p.read_text()

a = '\t"encoding/binary"\n\t"flag"\n'
assert s.count(a) == 1, 'imports'
s = s.replace(a, '\t"encoding/binary"\n\t"encoding/json"\n\t"flag"\n')

a = 'var PIR *pianopir.SimpleBatchPianoPIR\n'
assert s.count(a) == 1, 'globals'
s = s.replace(a, a + r'''
// Per-party CPU accounting added for the baseline computation measurement.
var prepRawDBCPU int64
var prepAllocCPU int64
var prepHintCPU int64
var prepHintWall float64
''')

a = 'func (g *PIRGraphInfo) Preprocess() {\n'
assert s.count(a) == 1, 'preprocess head'
s = s.replace(a, a + '\t__a0 := pianopir.CPUNanos()\n')

a = r'''	// now we set up the PIR
	g.PIR = pianopir.NewSimpleBatchPianoPIR(uint64(g.N), g.DBEntryByteNum, uint64(len(g.graph[0])), g.rawDB, 8)

	if g.skipPrep {
		g.PIR.DummyPreprocessing()
	} else {
		g.PIR.Preprocessing()
	}
}'''
assert s.count(a) == 1, 'preprocess body'
s = s.replace(a, r'''	// now we set up the PIR
	__a1 := pianopir.CPUNanos()
	g.PIR = pianopir.NewSimpleBatchPianoPIR(uint64(g.N), g.DBEntryByteNum, uint64(len(g.graph[0])), g.rawDB, 8)
	__a2 := pianopir.CPUNanos()
	__hw := time.Now()

	if g.skipPrep {
		g.PIR.DummyPreprocessing()
	} else {
		g.PIR.Preprocessing()
	}
	__a3 := pianopir.CPUNanos()
	prepRawDBCPU = __a1 - __a0
	prepAllocCPU = __a2 - __a1
	prepHintCPU = __a3 - __a2
	prepHintWall = time.Since(__hw).Seconds()
}''')

a = r'''	maintainenceTime := time.Duration(0)
	for i := 0; i < q; i++ {
		if i%100 == 0 {
			log.Printf("Processing query %d\n", i)
		}
		answers[i], _ = frontend.SearchKNN(queries[i], k, *stepN, *parallelN, *benchmarking)

		if queryEngine.PIR.FinishedBatchNum+uint64(*stepN)*uint64(*parallelN)+10 >= queryEngine.PIR.SupportBatchNum {
			// in this case we need to re-run the preprocessing
			start := time.Now()
			queryEngine.PIR.Preprocessing()
			end := time.Now()
			maintainenceTime += end.Sub(start)
		}
	}'''
assert s.count(a) == 1, 'query loop'
s = s.replace(a, r'''	maintainenceTime := time.Duration(0)
	perQuery := make([]map[string]float64, 0, q)
	maintenanceEvents := make([]map[string]float64, 0)
	for i := 0; i < q; i++ {
		if i%100 == 0 {
			log.Printf("Processing query %d\n", i)
		}
		__s0, __n0 := pianopir.ServerCPU()
		__c0 := pianopir.CPUNanos()
		__w0 := time.Now()
		answers[i], _ = frontend.SearchKNN(queries[i], k, *stepN, *parallelN, *benchmarking)
		__wall := time.Since(__w0).Seconds()
		__c1 := pianopir.CPUNanos()
		__s1, __n1 := pianopir.ServerCPU()
		perQuery = append(perQuery, map[string]float64{
			"query_index":      float64(i),
			"wall_s":           __wall,
			"cpu_total_s":      float64(__c1-__c0) / 1e9,
			"cpu_server_s":     float64(__s1-__s0) / 1e9,
			"cpu_client_s":     float64((__c1-__c0)-(__s1-__s0)) / 1e9,
			"server_pir_calls": float64(__n1 - __n0),
		})

		if queryEngine.PIR.FinishedBatchNum+uint64(*stepN)*uint64(*parallelN)+10 >= queryEngine.PIR.SupportBatchNum {
			// in this case we need to re-run the preprocessing
			start := time.Now()
			__m0 := pianopir.CPUNanos()
			__ms0, _ := pianopir.ServerCPU()
			queryEngine.PIR.Preprocessing()
			__m1 := pianopir.CPUNanos()
			__ms1, _ := pianopir.ServerCPU()
			end := time.Now()
			maintainenceTime += end.Sub(start)
			maintenanceEvents = append(maintenanceEvents, map[string]float64{
				"after_query":  float64(i),
				"wall_s":       end.Sub(start).Seconds(),
				"cpu_total_s":  float64(__m1-__m0) / 1e9,
				"cpu_server_s": float64(__ms1-__ms0) / 1e9,
			})
		}
	}''')

a = r'''		fmt.Fprintf(file, "** Recall: %f\n", recall)
		fmt.Fprintf(file, "-----------------------\n")

	}'''
assert s.count(a) == 1, 'report tail'
s = s.replace(a, r'''		fmt.Fprintf(file, "** Recall: %f\n", recall)
		fmt.Fprintf(file, "-----------------------\n")

	}

	if path := os.Getenv("PACMANN_CPU_REPORT"); path != "" {
		__sTot, __sCalls := pianopir.ServerCPU()
		report := map[string]interface{}{
			"dimension":                     dim,
			"vectors":                       n,
			"queries":                       q,
			"steps":                         *stepN,
			"parallel":                      *parallelN,
			"cpu_clock":                     "CLOCK_PROCESS_CPUTIME_ID, ns, all threads of this process",
			"server_role":                   "PianoPIRServer.PrivateQuery only; in Piano the offline phase is a raw database stream the client consumes, so the server performs no offline computation in this reference implementation",
			"cpu_prep_rawdb_build_s":        float64(prepRawDBCPU) / 1e9,
			"cpu_prep_pir_alloc_s":          float64(prepAllocCPU) / 1e9,
			"cpu_prep_client_hint_s":        float64(prepHintCPU) / 1e9,
			"wall_prep_client_hint_s":       prepHintWall,
			"support_batch_num":             queryEngine.PIR.SupportBatchNum,
			"searches_per_epoch":            float64(queryEngine.PIR.SupportBatchNum) / (float64(*stepN) * float64(*parallelN)),
			"cpu_server_total_s":            float64(__sTot) / 1e9,
			"server_pir_calls_total":        __sCalls,
			"cpu_whole_process_at_end_s":    float64(pianopir.CPUNanos()) / 1e9,
			"per_query":                     perQuery,
			"maintenance_events":            maintenanceEvents,
			"avg_online_wall_s_as_reported": avgTime,
			"total_query_num":               queryEngine.totalQueryNum,
			"succ_query_num":                queryEngine.succQueryNum,
		}
		b, _ := json.MarshalIndent(report, "", "  ")
		_ = os.WriteFile(path, b, 0644)
		log.Printf("Wrote CPU report to %s", path)
	}''')

p.write_text(s)
print('PATCH_OK')
