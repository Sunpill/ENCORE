#!/bin/bash
# Tiptoe test binary identical to the frozen one except that the three fixed TCP ports take TIPTOE_PORT_OFFSET,
# so several runs can share the server. Then smoke equality: frozen binary vs new binary (offset 0) vs two concurrent offsets.
set -euo pipefail
C=/encore/runs/seeds_pacimg_1103
T=/encore/runs/tiptoe_pca192_0922
OLD=/encore/runs/followup_0917/baselines
GO=/encore/base/goroot/go/bin/go
mkdir -p $C/build && cd $C/build
rm -rf tiptoe && cp -r $T/tiptoe tiptoe
[ -d gomodcache ] || cp -r $OLD/gomodcache gomodcache
[ -d gocache ] || cp -r $OLD/gocache gocache
python3 - tiptoe/search/utils/rpc.go <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
old = "const (\n  ServerPort = 1234\n  ServerPort2 = 1235\n  CoordinatorPort = 1237\n\n"
new = ("var portOffset, _ = strconv.Atoi(os.Getenv(\"TIPTOE_PORT_OFFSET\"))\n\nvar (\n  ServerPort = 1234 + portOffset\n"
       "  ServerPort2 = 1235 + portOffset\n  CoordinatorPort = 1237 + portOffset\n)\n\nconst (\n")
assert s.count(old) == 1 and s.count('  "net"\n') == 1
open(p, "w").write(s.replace(old, new).replace('  "net"\n', '  "net"\n  "os"\n'))
PY
diff -r $T/tiptoe tiptoe > rpc.diff || true
export PATH="$(dirname $GO):$PATH" GOPATH=$OLD/gopath GOMODCACHE=$C/build/gomodcache GOCACHE=$C/build/gocache GOPROXY=off GOFLAGS=-p=4 CGO_ENABLED=1
export CGO_CXXFLAGS="-std=c++20 -I$OLD/prefix/include -I$OLD/prefix/include/SEAL-4.1"
export CGO_CFLAGS="-I$OLD/prefix/include" CGO_LDFLAGS="-L$OLD/prefix/lib -L$OLD/prefix/lib64 -lstdc++"
export LD_LIBRARY_PATH=$OLD/prefix/lib:$OLD/prefix/lib64
(cd tiptoe && $GO test -c -o $C/build/tiptoe_ports.test ./search/protocol) > build.log 2>&1
sha256sum $C/build/tiptoe_ports.test $T/tiptoe.test > sha.txt

TT=/encore/runs/tiptoe_pca192_0922/tiptoe.test
run() {  # binary offset outdir cores
  env GOMAXPROCS=8 OMP_NUM_THREADS=8 TIPTOE_PORT_OFFSET=$2 MATCHED_INPUT=$T/smoke MATCHED_OUTPUT=$C/build/$3 MATCHED_QUERY_LIMIT=3 \
    taskset -c $4 $1 -test.run '^TestMatchedBaseline$' -test.v -test.timeout 20m > $C/build/$3.log 2>&1
}
rm -rf smoke_*
flock /encore/base/tiptoe_ports.lock bash -c "$(declare -f run); C=$C T=$T; run $TT 0 smoke_frozen 0-7"
run $C/build/tiptoe_ports.test 0 smoke_new0 0-7
run $C/build/tiptoe_ports.test 10000 smoke_a 8-15 & run $C/build/tiptoe_ports.test 10100 smoke_b 16-23 & wait
python3 - $C/build <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
def ranks(r): return [[(s["Row"], s["Score"]) for s in json.loads(l)["scores"]] for l in (d / r / "queries.jsonl").read_text().splitlines()]
ref = ranks("smoke_frozen")
out = {r: ranks(r) == ref for r in ["smoke_new0", "smoke_a", "smoke_b"]}
out["oracle_vs_frozen"] = [[s for s, _ in q] for q in ref] == [q[:len(r)] for q, r in zip(json.load(open("/encore/runs/tiptoe_pca192_0922/smoke/tiptoe_plaintext_oracle.json")), ref)]
print(json.dumps(out)); (d / "SMOKE_EQUAL.json").write_text(json.dumps(out))
PY
