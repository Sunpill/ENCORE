import re, sys, io
root = sys.argv[1]

# ---- batch-pir.go: diagnostic accounting only ----
p = root + "/pianopir/batch-pir.go"
s = open(p).read()

anchor = "\t// we make a map from index to their responses\n\tresponses := make(map[uint64][]uint64)\n"
assert anchor in s, "anchor A missing"
ins = anchor + """
	// ---- DIAG (counting only) ----
	DiagCalls++
	DiagTotalIdx += uint64(len(idx))
	DiagCap = uint64(queryNumToMake)
	{
		seen := make(map[uint64]bool, len(idx))
		for _, v := range idx {
			seen[v] = true
		}
		DiagDistinctIdx += uint64(len(seen))
		for i := uint64(0); i < p.config.PartitionNum; i++ {
			load := len(partitionQueries[i])
			if uint64(load) > DiagMaxLoad {
				DiagMaxLoad = uint64(load)
			}
			if load < diagHistMax {
				DiagLoadHist[load]++
			}
			if load > queryNumToMake {
				DiagOverflow += uint64(load - queryNumToMake)
			}
			for c := 0; c < diagHistMax; c++ {
				if load < c {
					DiagServedIfCap[c] += uint64(load)
				} else {
					DiagServedIfCap[c] += uint64(c)
				}
			}
		}
		DiagReqTotal += uint64(len(idx))
	}
	// ---- end DIAG ----
"""
s = s.replace(anchor, ins, 1)

old = """			if partitionQueries[i][j] == DefaultValue {
				_, _ = p.subPIR[i].Query(0, false) // just make a dummy query
			} else {
				query, _ := p.subPIR[i].Query(partitionQueries[i][j]-i*p.config.PartitionSize, true)"""
assert old in s, "anchor B missing"
new = """			if partitionQueries[i][j] == DefaultValue {
				_, __derr := p.subPIR[i].Query(0, false) // just make a dummy query
				DiagDummyIssued++
				DiagClassify(__derr)
			} else {
				query, __rerr := p.subPIR[i].Query(partitionQueries[i][j]-i*p.config.PartitionSize, true)
				DiagRealIssued++
				DiagClassify(__rerr)"""
s = s.replace(old, new, 1)

old2 = """		if response, ok := responses[idx[i]]; ok {
			ret[i] = response
		} else {"""
assert old2 in s, "anchor C missing"
new2 = """		if response, ok := responses[idx[i]]; ok {
			DiagOutServed++
			ret[i] = response
		} else {
			DiagOutMissing++"""
s = s.replace(old2, new2, 1)
open(p, "w").write(s)

# ---- private-search.go: dump the diagnostic report ----
p2 = root + "/private-search.go"
t = open(p2).read()
a = '\tlog.Println("Success rate: ", float32(queryEngine.succQueryNum)/float32(queryEngine.totalQueryNum))\n'
assert a in t, "anchor D missing"
t = t.replace(a, a + '\tpianopir.DiagDump(os.Getenv("PACMANN_DIAG_REPORT"))\n', 1)
open(p2, "w").write(t)
print("patched")
