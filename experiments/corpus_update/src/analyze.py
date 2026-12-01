"""Saturation arithmetic over the measured per-bucket re-preprocessing cost.
Every derived quantity is labelled. Nothing here is a new measurement."""
import json
from pathlib import Path
R = Path('/encore/runs/corpus_update_0924')
pir = json.loads((R / 'pir/COMPLETE.json').read_text())
geo = json.loads((R / 'geometry/GEOMETRY.json').read_text())
geo2 = json.loads((R / 'geometry/GEOMETRY2.json').read_text())
ins = json.loads((R / 'insertion/INSERTION.json').read_text())

CORES_PER_BUCKET = 4          # the published server-side allocation, cores 24-27
MACHINE_CORES = 64            # physical cores on this server
CITED_UPDATES_PER_DAY = 100e6  # Section III-B, Brave

s = pir['summary']
nb_c, nb_t = s['cluster']['buckets_dirtied_by_one_update'], s['text']['buckets_dirtied_by_one_update']
c_off = s['cluster']['per_bucket_offline_s']['mean']
t_off = s['text']['per_bucket_offline_s']['mean']
c_tot = s['cluster']['per_bucket_total_setup_s']['mean']
t_tot = s['text']['per_bucket_total_setup_s']['mean']
B_c, B_t = s['cluster']['buckets_in_stage'], s['text']['buckets_in_stage']

out = {'labels': {
    'measured': 'wall clock read from the actor READY.json of a real preprocessing run',
    'arithmetic': 'derived only from measured parts, by multiplication/division',
    'UNMEASURED': 'not measured in this job'}}

out['measured_per_bucket_s'] = dict(
    cluster_offline=c_off, cluster_total_setup=c_tot,
    text_offline=t_off, text_total_setup=t_tot,
    published_cluster_offline=267.154525718, published_text_offline=73.492402795,
    label='measured')

upd_off = nb_c * c_off + nb_t * t_off
upd_tot = nb_c * c_tot + nb_t * t_tot
full_off = B_c * c_off + B_t * t_off
full_tot = B_c * c_tot + B_t * t_tot
out['one_in_place_update'] = dict(
    cluster_buckets=nb_c, text_buckets=nb_t, total_buckets=nb_c + nb_t,
    of_240_buckets=f'{nb_c + nb_t}/{B_c + B_t}',
    sequential_offline_s=upd_off, sequential_total_setup_s=upd_tot,
    core_seconds_offline=upd_off * CORES_PER_BUCKET,
    core_seconds_total_setup=upd_tot * CORES_PER_BUCKET,
    whole_machine_seconds_if_perfectly_parallel=upd_tot * CORES_PER_BUCKET / MACHINE_CORES,
    label='arithmetic over measured per-bucket wall times')

out['full_rebuild'] = dict(
    cluster_buckets=B_c, text_buckets=B_t,
    sequential_offline_s=full_off, sequential_offline_h=full_off / 3600,
    sequential_total_setup_s=full_tot, sequential_total_setup_h=full_tot / 3600,
    core_seconds_total_setup=full_tot * CORES_PER_BUCKET,
    updates_that_cost_one_full_rebuild=full_tot / upd_tot,
    updates_that_cost_one_full_rebuild_offline_only=full_off / upd_off,
    label='arithmetic over measured per-bucket wall times')

wm = upd_tot * CORES_PER_BUCKET / MACHINE_CORES
out['saturation'] = dict(
    updates_per_second_one_server=1.0 / wm,
    updates_per_day_one_server=86400.0 / wm,
    cited_updates_per_day=CITED_UPDATES_PER_DAY,
    cited_updates_per_second=CITED_UPDATES_PER_DAY / 86400.0,
    shortfall_factor=(CITED_UPDATES_PER_DAY / 86400.0) / (1.0 / wm),
    servers_needed_for_cited_rate=(CITED_UPDATES_PER_DAY / 86400.0) / (1.0 / wm),
    years_for_one_server_to_absorb_one_day_of_churn=CITED_UPDATES_PER_DAY * wm / (365.25 * 86400.0),
    arithmetic=('one update costs %.4f s of 64-core machine time '
                '(= %d dirtied buckets x measured per-bucket setup x 4 cores / 64 cores); '
                '1/%.4f = %.6f updates/s = %.1f updates/day; the cited rate is '
                '100,000,000/day = 1157.41/s; 1157.41 / %.6f = %.0fx.') % (
        wm, nb_c + nb_t, wm, 1.0 / wm, 86400.0 / wm, 1.0 / wm,
        (CITED_UPDATES_PER_DAY / 86400.0) / (1.0 / wm)),
    label='arithmetic',
    caveats=('Assumes perfect linear scaling of 16 concurrent 4-core bucket preprocessings to '
             '64 cores, which is generous: each cluster-bucket preprocessing holds about 14.2 GiB '
             'resident, so 16 concurrent ones need about 227 GiB of the 503 GiB on this machine, '
             'and memory bandwidth contention is UNMEASURED. It also compares a 2.68M-document '
             'NQ index against a web-scale index; a larger corpus means more clusters, more '
             'buckets and wider records, so the real per-update cost would be higher, not lower.'))

out['insertions_are_worse'] = dict(
    text_cap_rise_fraction=geo2['text_R32']['empirical_fraction_of_insertions_that_rebuild_whole_stage'],
    cluster_cap_rise_fraction=geo2['cluster_p128']['empirical_fraction_of_insertions_that_rebuild_whole_stage'],
    text_full_stage_offline_s=B_t * t_off,
    cluster_full_stage_offline_s=B_c * c_off,
    expected_extra_offline_s_per_insertion=(
        geo2['text_R32']['empirical_fraction_of_insertions_that_rebuild_whole_stage'] * B_t * t_off +
        geo2['cluster_p128']['empirical_fraction_of_insertions_that_rebuild_whole_stage'] * B_c * c_off),
    label='arithmetic over measured per-bucket times and measured PBC geometry',
    note=('An insertion adds a new record id, so the public per-bucket capacity cap = max bucket '
          'occupancy can rise. When it does, every bucket of that stage changes padded size and '
          'the whole stage must be re-preprocessed. Measured over 256 consecutive appended ids: '
          '7.42% of text insertions and 2.34% of cluster insertions raise cap. Declaring cap with '
          'fixed headroom instead of tracking the exact maximum removes this term entirely and is '
          'the one clearly cheap fix this design admits.'))

out['capacity_padding'] = dict(
    capacity_c=982, cells=4096, documents=2681468,
    cells_already_at_c=ins['initial_occupancy']['cells_full_at_982'],
    fraction_of_arrivals_whose_nearest_cell_is_already_full=ins['initial_occupancy']['arrivals_whose_top1_is_already_full'],
    total_free_slots=ins['capacity_upper_bound']['total_free_slots'],
    insertions_before_overflow=ins['summary'],
    label='measured simulation over the deployed occupancy and recomputed cosine routing')

# ---- how much of a bucket does one record actually occupy? ------------------------
# Layout is fixed by inspire_actor.rs server(): row = rid % rows, sub = (rid/rows) % degree,
# col = (position/gamma)*degree*gamma + sub*gamma + position%gamma, gamma = poly_len = 2048.
def occupancy(rows, degree, limbs, cols, gamma=2048):
    pos = range(limbs)
    groups = sorted({((p // gamma) * degree * gamma + 0 * gamma + p % gamma) // gamma for p in pos})
    return dict(rows=rows, degree=degree, record_limbs=limbs, db_cols=cols,
                db_cols_prime_packing_groups=cols // gamma,
                packing_groups_touched_by_one_record=len(groups),
                rows_touched_by_one_record=1,
                hint_work_redundancy_factor=rows,
                packing_work_redundancy_factor=(cols // gamma) / len(groups))

out['single_record_footprint'] = dict(
    cluster=occupancy(2048, 1, 127794, 129024),
    text=occupancy(16384, 16, 1093, 32768),
    label='arithmetic over the deployed matrix layout in inspire_actor.rs',
    measured_evidence_cost_is_record_count_independent=(
        'Published cluster buckets with 147 records (batch 64) and 88 records (batch 128) cost '
        '264.88 s and 267.15 s of offline: the same, because both are one 2048-row x 129,024-col '
        'matrix. Per-bucket cost is set by the record WIDTH, not by how many records the bucket '
        'holds, so there is no smaller re-preprocessing unit than a whole bucket today.'),
    note=('Cluster buckets use 88 of 2048 matrix rows (4.3%); the rest is zero padding forced by '
          'rows >= poly_len = 2048. The SimplePIR hint is a linear map of the matrix, so in '
          'principle a one-row change needs 1/2048 of the hint work; the InspiRING packing '
          'precomputation, however, is dirtied in all 63 of 63 column groups by one cluster '
          'record, so it cannot be narrowed at all. For text buckets one record touches 1 of 16 '
          'groups, so both parts could in principle be narrowed about 16x. The measured hint '
          'fraction of the offline cost is in split/COMPLETE.json.'))

try:
    sp = json.loads((R / 'split/COMPLETE.json').read_text())
    out['hint_vs_packing_measured'] = {r['case']['stage']: r['measured'] for r in sp['results']}
    out['hint_vs_packing_measured']['label'] = 'measured'
except FileNotFoundError:
    out['hint_vs_packing_measured'] = 'UNMEASURED: split/COMPLETE.json absent'

(R / 'ANALYSIS.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
