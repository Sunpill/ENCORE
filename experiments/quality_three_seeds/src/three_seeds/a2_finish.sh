#!/bin/bash
# A2 aggregation: archive the 2026-09-30 primary, rebuild the primary on the legacy input for all six
# corpora, recompute every downstream table, and quantify the move. Idempotent.
set -u
R=/encore/runs/quality_seeds_0930
PY=/encore/base/micromamba/envs/encbench/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
cd "$R" || exit 10
A=results/archive_20260930
mkdir -p $A/per_query work/mappings

echo "=== 1. which corpora have a usable legacy build"
"$PY" - <<'EOF'
import json, pathlib
R = pathlib.Path('/encore/runs/quality_seeds_0930')
order = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
ok = []
for ds in order:
    need = [R / 'results/cells' / ds / f'{ds}__leg_s{s}__core.json' for s in (1, 2, 3)]
    ext = [R / 'results/cells' / ds / f'{ds}__leg_s{s}__extended.json' for s in (1, 2, 3)]
    k1 = R / f'work/kmeans/{ds}__legacy__seed1/KMEANS.json'
    good = all(p.exists() for p in need) and k1.exists() and json.loads(k1.read_text())['identical_to_published']
    ok.append(dict(dataset=ds, legacy_core=all(p.exists() for p in need),
                   legacy_extended=all(p.exists() for p in ext),
                   centroid_gate=k1.exists() and json.loads(k1.read_text())['identical_to_published'], usable=good))
(R / 'work/a2/usable.json').write_text(json.dumps(ok, indent=1))
print(json.dumps(ok, indent=1))
EOF

echo "=== 2. archive the 2026-09-30 primary artefacts (only once)"
if [ ! -e $A/TABLES.json ]; then
  cp results/TABLES.json results/TABLES.md results/TABLES_extended.json results/TABLES_extended.md $A/ 2>/dev/null
  cp results/RECORD_TABLES_ko.md $A/ 2>/dev/null
  cp results/per_query/*.json $A/per_query/ 2>/dev/null
  cp results/per_query/MANIFEST.json $A/per_query/ 2>/dev/null
  echo "archived"
else
  echo "archive already present; left as it is"
fi

echo "=== 3. mappings"
"$PY" - <<'EOF'
import json, pathlib
R = pathlib.Path('/encore/runs/quality_seeds_0930')
order = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
usable = {d['dataset']: d for d in json.loads((R / 'work/a2/usable.json').read_text())}
m = pathlib.Path(R / 'work/mappings')
# the mapping reported on 2026-09-30: pub_s1 + sub_s2/sub_s3, except NQ which already used leg
old = {ds: ({'1': 'pub_s1', '2': 'leg_s2', '3': 'leg_s3'} if ds == 'nq'
            else {'1': 'pub_s1', '2': 'sub_s2', '3': 'sub_s3'}) for ds in order}
(m / 'primary_20260930.json').write_text(json.dumps(dict(
    name='as reported 2026-09-30: s=1 published build; NQ s=2,3 legacy input; other five corpora substitute input',
    scope='core', builds=old), indent=1))
# the new primary: published centroids at s=1, legacy input at s=2,3, wherever the legacy build is usable
new = {ds: ({'1': 'pub_s1', '2': 'leg_s2', '3': 'leg_s3'} if usable[ds]['usable'] else old[ds]) for ds in order}
fell_back = [ds for ds in order if not usable[ds]['usable']]
name = 'A2 primary: s=1 published centroids (pub_s1), s=2,3 regenerated PUBLISHED legacy FP16 input (leg_s2, leg_s3)'
if fell_back:
    name += '; STILL ON THE SUBSTITUTE INPUT (legacy regeneration failed): ' + ', '.join(fell_back)
(m / 'primary.json').write_text(json.dumps(dict(name=name, scope='core', builds=new), indent=1))
e = dict(name=name, scope='extended', builds={ds: v for ds, v in new.items()
         if usable[ds]['legacy_extended'] or not usable[ds]['usable']})
(m / 'primary_extended.json').write_text(json.dumps(e, indent=1))
# uniform legacy-input 3-seed control
leg = {ds: {'1': 'leg_s1', '2': 'leg_s2', '3': 'leg_s3'} for ds in order if usable[ds]['usable']}
(m / 'control_legacy_all.json').write_text(json.dumps(dict(
    name='control: all three seeds on the regenerated published legacy FP16 input', scope='core', builds=leg), indent=1))
(m / 'control_legacy_all_extended.json').write_text(json.dumps(dict(
    name='control: all three seeds on the regenerated published legacy FP16 input', scope='extended',
    builds={ds: v for ds, v in leg.items() if usable[ds]['legacy_extended']}), indent=1))
print('new primary:', json.dumps(new))
print('fell back to the substitute input:', fell_back)
EOF

echo "=== 4. reference aggregation of the 2026-09-30 mapping (for the delta)"
taskset -c 62,63,126,127 "$PY" src/aggregate.py work/mappings/primary_20260930.json $A/aggregate || exit 21

echo "=== 5. new primary aggregation (rewrites results/per_query seed2,3 and mean3 + TABLES)"
taskset -c 62,63,126,127 "$PY" src/aggregate.py work/mappings/primary.json results || exit 22
taskset -c 62,63,126,127 "$PY" src/aggregate_extended.py work/mappings/primary_extended.json results || exit 23

echo "=== 6. uniform legacy control"
taskset -c 62,63,126,127 "$PY" src/aggregate.py work/mappings/control_legacy_all.json results/control_legacy_all || exit 24
taskset -c 62,63,126,127 "$PY" src/aggregate_extended.py work/mappings/control_legacy_all_extended.json results/control_legacy_all || exit 25

echo "=== 7. gates: leg_s1 vs pub_s1 per query"
taskset -c 62,63,126,127 "$PY" src/pub_vs_leg.py $(/usr/bin/python3 -c "
import json; print(' '.join(d['dataset'] for d in json.load(open('work/a2/usable.json')) if d['usable']))") \
  > logs/a2/pub_vs_leg.log 2>&1 || exit 26
tail -2 logs/a2/pub_vs_leg.log

echo "=== 8. delta against 2026-09-30"
taskset -c 62,63,126,127 "$PY" src/diff_mappings.py $A/aggregate/TABLES.json results/TABLES.json results/A2_DELTA || exit 27

echo "=== 9. record tables and hashes"
taskset -c 62,63,126,127 "$PY" src/record_tables.py > logs/a2/record_tables.log 2>&1 || exit 28
taskset -c 62,63,126,127 /usr/bin/python3 src/finalize.py || exit 29

date +%FT%T > work/a2/FINISH.done
"$PY" - <<'EOF'
import json, pathlib, time
R = pathlib.Path('/encore/runs/quality_seeds_0930')
(R / 'A2_COMPLETE.json').write_text(json.dumps(dict(
    status='PASS', finished=time.time(),
    usable=json.loads((R / 'work/a2/usable.json').read_text()),
    primary=json.loads((R / 'work/mappings/primary.json').read_text())['builds'],
    note='A2: the five non-NQ corpora re-measured on the regenerated published legacy FP16 k-means '
         'training input; the substitute-input results are kept in results/control_subinput/ and the '
         '2026-09-30 primary in results/archive_20260930/.'), indent=1))
print('A2_COMPLETE.json written')
EOF
echo "=== a2_finish done $(date +%FT%T)"
