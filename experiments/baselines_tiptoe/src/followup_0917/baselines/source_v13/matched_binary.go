package corpus

import (
    "encoding/json"
    "os"
)

func ReadMatchedBinary(file, boundaries string, slots, bits uint64) *Corpus {
    raw, err := os.ReadFile(file)
    if err != nil { panic(err) }
    data, err := os.ReadFile(boundaries)
    if err != nil { panic(err) }
    var bounds []uint64
    if err = json.Unmarshal(data, &bounds); err != nil { panic(err) }
    if len(raw) % int(slots) != 0 || bounds[len(bounds)-1] * slots != uint64(len(raw)) { panic("invalid matched corpus dimensions") }
    c := new(Corpus)
    c.params = Params{NumDocs: uint64(len(raw))/slots, EmbeddingSlots: slots, SlotBits: bits}
    c.embeddings = make([]int8, len(raw))
    for i, b := range raw { c.embeddings[i] = int8(b) }
    c.embeddingsClusterMap = make(map[uint]uint)
    for i := 0; i < len(bounds)-1; i++ { c.embeddingsClusterMap[uint(i)] = uint(bounds[i]*slots) }
    c.maxClusterId = uint(len(bounds)-2)
    return c
}
