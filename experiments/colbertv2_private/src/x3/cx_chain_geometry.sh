#!/bin/bash
# Chain D (NQ only): per run and bit width: export the page store -> layout gate -> bucket geometry and
# bytes -> delete the page store. Deletes the three NQ indexes at the end. CPU only.
set -u
source /encore/runs/colbert_x3_0930/src/cx_env.sh
cd $CX_ROOT
CPUS=46-47,110-111
G=results/geometry
mkdir -p $G work/nq/markers
[ -f work/nq/markers/geometry.done ] && exit 0
if [ ! -f $G/REFERENCE.json ]; then
  $CX_SRC/cx_run.sh geometry_reference none $CPUS cx_geometry.py --reference --out $CX_ROOT/$G/REFERENCE.json \
    || { echo "reference regression failed" | tee work/nq/markers/geometry.FAILED; exit 1; }
fi
for r in 1 2 3; do
  for b in 1 2; do
    [ -f work/STOP ] && { echo "STOP file present"; exit 9; }
    tag=nq_r${r}_b${b}
    [ -f $G/$tag.json ] && continue
    pages=work/nq/pages_r${r}_b${b}
    rm -rf $CX_ROOT/$pages
    $CX_SRC/cx_run.sh geom_export_$tag none $CPUS cx_export_pages.py --index $CX_ROOT/work/nq/r$r/index \
      --out $CX_ROOT/$pages --nbits $b \
      || { echo "export failed $tag" | tee work/nq/markers/geometry.FAILED; exit 1; }
    $CX_SRC/cx_run.sh geom_gate_$tag none $CPUS cx_layout_gate.py --export $CX_ROOT/$pages/EXPORT_COMPLETE.json \
      --out $CX_ROOT/$G/gate_$tag.json \
      || { echo "layout gate failed $tag" | tee work/nq/markers/geometry.FAILED; exit 1; }
    $CX_SRC/cx_run.sh geom_buckets_$tag none $CPUS cx_geometry.py --export $CX_ROOT/$pages/EXPORT_COMPLETE.json \
      --gate $CX_ROOT/$G/gate_$tag.json --reference-file $CX_ROOT/$G/REFERENCE.json --out $CX_ROOT/$G/$tag.json \
      || { echo "bucket geometry failed $tag" | tee work/nq/markers/geometry.FAILED; exit 1; }
    mkdir -p $G/manifests
    cp $pages/EXPORT_COMPLETE.json $G/manifests/EXPORT_COMPLETE_$tag.json
    cp $pages/page_directory.npz $G/manifests/page_directory_$tag.npz
    rm -rf $CX_ROOT/$pages
    echo "$(date -Is) geometry complete $tag" >> logs/chain_geometry.log
  done
done
rm -rf $CX_ROOT/work/nq/r1 $CX_ROOT/work/nq/r2 $CX_ROOT/work/nq/r3 $CX_ROOT/work/nq/claims
echo "$(date -Is) NQ indexes deleted" >> logs/chain_geometry.log
date -Is > work/nq/markers/geometry.done
