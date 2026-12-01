package pianopir

// Diagnostic-only accounting for the batch-PIR placement/capacity behaviour.
// Nothing here changes what the protocol does; it only counts.

import (
	"encoding/json"
	"os"
	"strconv"
	"strings"
)

const diagHistMax = 200

var (
	DiagCalls       uint64
	DiagTotalIdx    uint64
	DiagDistinctIdx uint64
	DiagCap         uint64
	DiagMaxLoad     uint64
	DiagOverflow    uint64 // requested slots never issued to a sub-PIR
	DiagOutServed   uint64 // output slots that got a real response
	DiagOutMissing  uint64 // output slots zero-filled
	DiagRealIssued  uint64
	DiagDummyIssued uint64

	DiagErrExceedMax uint64
	DiagErrChunk     uint64
	DiagErrRange     uint64
	DiagErrNoHint    uint64
	DiagErrOther     uint64
	DiagErrNone      uint64

	DiagLoadHist    [diagHistMax]uint64
	DiagServedIfCap [diagHistMax]uint64
	DiagReqTotal    uint64
)

func DiagClassify(err error) {
	if err == nil {
		DiagErrNone++
		return
	}
	s := err.Error()
	switch {
	case strings.Contains(s, "exceed the maximum number of queries"):
		DiagErrExceedMax++
	case strings.Contains(s, "too many queries in chunk"):
		DiagErrChunk++
	case strings.Contains(s, "out of range"):
		DiagErrRange++
	case strings.Contains(s, "no hit hint"):
		DiagErrNoHint++
	default:
		DiagErrOther++
	}
}

func DiagDump(path string) {
	if path == "" {
		return
	}
	hist := map[string]uint64{}
	for i, v := range DiagLoadHist {
		if v != 0 {
			hist[strconv.Itoa(i)] = v
		}
	}
	served := map[string]uint64{}
	for i, v := range DiagServedIfCap {
		if v != 0 {
			served[strconv.Itoa(i)] = v
		}
	}
	out := map[string]interface{}{
		"calls":              DiagCalls,
		"total_idx":          DiagTotalIdx,
		"distinct_idx":       DiagDistinctIdx,
		"cap_per_partition":  DiagCap,
		"max_partition_load": DiagMaxLoad,
		"overflow_slots":     DiagOverflow,
		"out_served":         DiagOutServed,
		"out_missing":        DiagOutMissing,
		"real_issued":        DiagRealIssued,
		"dummy_issued":       DiagDummyIssued,
		"err_exceed_max":     DiagErrExceedMax,
		"err_chunk":          DiagErrChunk,
		"err_range":          DiagErrRange,
		"err_no_hint":        DiagErrNoHint,
		"err_other":          DiagErrOther,
		"err_none":           DiagErrNone,
		"partition_load_hist": hist,
		"served_if_cap":       served,
		"requested_slots":     DiagReqTotal,
	}
	b, _ := json.MarshalIndent(out, "", "  ")
	_ = os.WriteFile(path, b, 0644)
}
