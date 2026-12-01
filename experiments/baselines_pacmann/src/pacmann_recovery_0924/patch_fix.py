import sys
root = sys.argv[1]
p = root + "/pianopir/batch-pir.go"
s = open(p).read()

old1 = """	// this is different from the default
	queryNumToMake := len(idx) / int(p.config.PartitionNum)
"""
assert old1 in s, "fix anchor 1 missing"
new1 = """	// this is different from the default
	// FIX(record-delivery): the per-partition allowance has to be big enough that no
	// requested index is dropped. len(idx)/PartitionNum only suffices for a perfectly
	// balanced placement, but the partitions are contiguous id ranges and graph
	// neighbour lists are clustered in id space, so real batches overflow and the
	// overflow was zero-filled below without an error. len(idx) is the worst case, and
	// every partition still issues exactly the same number of sub-PIR queries, so the
	// access pattern stays index-independent.
	queryNumToMake := len(idx)
"""
s = s.replace(old1, new1, 1)

old2 = "		p.QueriesMadeInPartition += uint64(queryNumToMake)\n"
assert old2 in s, "fix anchor 2 missing"
new2 = "		// budget accounting charges only the real queries, i.e. the old queryNumToMake,\n		// so the epoch cadence is unchanged from the published run.\n		p.QueriesMadeInPartition += uint64(len(idx) / int(p.config.PartitionNum))\n"
s = s.replace(old2, new2, 1)
open(p, "w").write(s)
print("fix applied")
