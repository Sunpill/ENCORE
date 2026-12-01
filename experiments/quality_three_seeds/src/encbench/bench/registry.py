import os
"""Encoder pairs, datasets, conditions, constants, and published reference numbers.

Every published number carries its source. G0 numbers are the harness gates (brief S2).
"""

# --- encoders -------------------------------------------------------------
# priority: 0=G0-only, 1=must, 2=should, 3=nice
ENCODERS = {
    "lateon": dict(
        pair="P1", role="li", hf="lightonai/LateOn", priority=1),
    "denseon": dict(
        pair="P1", role="dense", hf="lightonai/DenseOn", priority=1,
        # model card: CLS pooling, cosine, prompts "query: " / "document: "
        q_prefix="query: ", d_prefix="document: "),
    "colbert-zero": dict(
        pair="P2", role="li", hf="lightonai/ColBERT-Zero", priority=1),
    "modernbert-embed": dict(
        pair="P2", role="dense", hf="nomic-ai/modernbert-embed-base", priority=1,
        q_prefix="search_query: ", d_prefix="search_document: "),
    "gte-moderncolbert": dict(
        pair="P3", role="li", hf="lightonai/GTE-ModernColBERT-v1", priority=1),
    "gte-modernbert": dict(
        pair="P3", role="dense", hf="Alibaba-NLP/gte-modernbert-base", priority=1),
    "colbertv2": dict(
        pair="R1", role="li", hf="colbert-ir/colbertv2.0", priority=1,
        # ColBERTv2 paper BEIR protocol: doc maxlen 300. G0-a gates this config;
        # the repo-default run is recorded alongside as a diagnostic.
        document_length=300),
    "xtr-base": dict(
        pair="P4", role="li", hf="google/xtr-base-en", priority=2, arch="xtr",
        query_length=64, document_length=256,   # chosen, no authoritative source; recorded
        chunk_docs=4000),                       # 768-d tokens: keep encode chunks ~1.6GB
    "gtr-t5": dict(
        pair="P4", role="dense", hf="sentence-transformers/gtr-t5-base", priority=2),
    "answerai-colbert-small": dict(
        pair="R2", role="li", hf="answerdotai/answerai-colbert-small-v1", priority=3),
    "bge-small": dict(
        pair="R2", role="dense", hf="BAAI/bge-small-en-v1.5", priority=3,
        q_prefix="Represent this sentence for searching relevant passages: "),
    "bge-base": dict(
        pair="G0", role="dense", hf="BAAI/bge-base-en-v1.5", priority=0,
        q_prefix="Represent this sentence for searching relevant passages: ",
        msmarco_only=True),
}

PAIR_ORDER = ["P1", "P2", "P3", "R1", "P4", "R2", "G0"]

# --- datasets -------------------------------------------------------------
# (name, beir_name, expected_docs, split)
DATASETS = [
    ("scifact",       "scifact",          5183,    "test"),
    ("nfcorpus",      "nfcorpus",         3633,    "test"),
    ("arguana",       "arguana",          8674,    "test"),
    ("scidocs",       "scidocs",          25657,   "test"),
    ("fiqa",          "fiqa",             57638,   "test"),
    ("trec-covid",    "trec-covid",       171332,  "test"),
    ("touche2020",    "webis-touche2020", 382545,  "test"),
    ("quora",         "quora",            522931,  "test"),
    ("nq",            "nq",               2681468, "test"),
    ("dbpedia",       "dbpedia-entity",   4635922, "test"),
    ("hotpotqa",      "hotpotqa",         5233329, "test"),
    ("fever",         "fever",            5416568, "test"),
    ("climate-fever", "climate-fever",    5416593, "test"),
    ("msmarco",       "msmarco",          8841823, "dev"),
]
DATASET = {d[0]: dict(beir=d[1], docs=d[2], split=d[3]) for d in DATASETS}
BEIR13 = [d[0] for d in DATASETS if d[0] != "msmarco"]

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"

# corpora above this doc count use the streaming encode path (no cached fp16 tokens)
BIG_DOCS = 600_000

# --- G0 gates (brief S2) --------------------------------------------------
G0 = {
    "G0-a": dict(job="R1-colbertv2__scifact__exact",          published=0.6930, tol=0.010),
    "G0-b": dict(job="P3-gte-moderncolbert__msmarco__exact",  published=0.4532, tol=0.010),
    "G0-c": dict(job="G0-bge-base__msmarco__exact",           published=0.4135, tol=0.010),
}

# --- C2 (PLIR pipeline) constants (brief S3.3) ----------------------------
C2 = dict(
    L_MAX=65536,
    MIN_TOKENS_PER_CELL=64,   # L = min(L_MAX, 2^floor(log2(n_tokens / 64)))
    CAP_FACTOR=2.0,           # cap = 2 x mean cell occupancy
    SPILL_CANDIDATES=8,       # chosen: greedy spill over top-8 nearest cells; recorded
    ASSIGN_GROUP_PROBE=16,    # two-level doc assignment probes top-16 groups; recorded
    PQ_POSTING_BYTES=32,
    PQ_CAND_BYTES=64,
    PROBE_L=2,                # cells probed per query token
    R=256,                    # candidates re-ranked
    K=10,
    KMEANS_ITERS=20,
    KMEANS_SAMPLE_PER_CELL=256,   # sample tokens = min(all, 256*L)
    PQ_TRAIN_TOKENS=2_000_000,
    SEED=42,
)

# --- C3 (sv-private control) constants (brief S3.3) -----------------------
C3 = dict(
    TARGET_CLUSTER_DOCS=1024,  # K_c = clamp(2^round(log2(N/1024)), 16, 65536); chosen, recorded
    PROBE_FRACS=[0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00],
    KMEANS_ITERS=20,
    SEED=42,
)

# --- C1 PLAID search params (pylate 1.6 defaults; recorded) ---------------
PLAID_PARAMS = dict(nbits=4, kmeans_niters=4, n_ivf_probe=8, n_full_scores=8192)
PLAID_ADD_BATCH_DOCS = 60_000   # 500k OOMs: update_centroids puts the whole batch on one GPU in fp32 (~71GB); linear in batch
PLAID_FIRST_BATCH_DOCS = 500_000   # wide first batch so centroid training sees a broad sample

PLAID_NONFAST_DATASETS = {"nq", "dbpedia", "hotpotqa", "fever", "climate-fever", "msmarco"}  # measured fast_plaid residency ~150B/token; all >230M-token corpora project past 44GB   # fast_plaid index exceeds 46GB GPU at 8.8M; Stanford path is disk-based (gate-validated on SciFact: 0.68805 vs pub 0.693)
TOPK_RUNFILE = int(os.environ.get("ENCBENCH_TOPK", "100"))

# --- published per-dataset reference points (for REPORT comparison only;
# --- NOT gates). Source: HF model cards fetched 2026-07-28 (nDCG@10 * 100).
PUBLISHED_CARDS = {
    "lateon": dict(source="hf card lightonai/LateOn 2026-07-28", beir15_avg=57.22,
                   scifact=76.61, nfcorpus=37.79, arguana=50.52, scidocs=21.90,
                   fiqa=53.12, trec_covid=83.60, touche2020=30.52, quora=89.67,
                   nq=63.91, dbpedia=45.99, hotpotqa=79.98, fever=92.02,
                   climate_fever=39.67, msmarco=45.67),
    "colbert-zero": dict(source="hf card lightonai/LateOn 2026-07-28", beir15_avg=55.39,
                   scifact=76.33, nfcorpus=37.21, arguana=52.82, scidocs=19.84,
                   fiqa=42.50, trec_covid=78.27, touche2020=36.24, quora=85.19,
                   nq=61.82, dbpedia=47.43, hotpotqa=79.45, fever=90.52,
                   climate_fever=35.90, msmarco=45.95),
    "gte-moderncolbert": dict(source="hf card lightonai/LateOn 2026-07-28", beir15_avg=54.75,
                   scifact=76.33, nfcorpus=37.83, arguana=47.52, scidocs=19.22,
                   fiqa=45.25, trec_covid=84.84, touche2020=31.25, quora=86.71,
                   nq=61.62, dbpedia=47.56, hotpotqa=77.48, fever=87.67,
                   climate_fever=31.33, msmarco=45.60),
    "colbertv2": dict(source="hf card lightonai/LateOn 2026-07-28 (their citation)", beir15_avg=48.63,
                   scifact=68.90, nfcorpus=33.70, arguana=46.50, scidocs=15.40,
                   fiqa=35.40, trec_covid=72.60, touche2020=26.00, quora=85.50,
                   nq=52.40, dbpedia=45.20, hotpotqa=67.50, fever=78.50,
                   climate_fever=17.60, msmarco=46.00),
    "answerai-colbert-small": dict(source="hf card lightonai/LateOn 2026-07-28", beir15_avg=53.79,
                   scifact=74.77, nfcorpus=37.30, arguana=50.09, scidocs=18.42,
                   fiqa=41.15, trec_covid=84.59, touche2020=25.69, quora=87.72,
                   nq=59.10, dbpedia=45.58, hotpotqa=76.11, fever=90.96,
                   climate_fever=33.07, msmarco=43.50),
    "denseon": dict(source="hf card lightonai/DenseOn 2026-07-28", beir15_avg=56.20,
                   scifact=75.95, nfcorpus=39.03, arguana=54.65, scidocs=22.35,
                   fiqa=53.86, trec_covid=82.33, touche2020=28.43, quora=89.31,
                   nq=59.25, dbpedia=44.65, hotpotqa=74.51, fever=90.69,
                   climate_fever=37.49, msmarco=43.58),
    "modernbert-embed": dict(source="hf card lightonai/DenseOn 2026-07-28", beir15_avg=52.89,
                   scifact=69.63, nfcorpus=33.40, arguana=48.96, scidocs=18.59,
                   fiqa=40.59, trec_covid=84.15, touche2020=31.91, quora=88.85,
                   nq=62.15, dbpedia=41.50, hotpotqa=67.11, fever=87.35,
                   climate_fever=35.67, msmarco=41.47),
    "gte-modernbert": dict(source="hf card lightonai/DenseOn 2026-07-28", beir15_avg=55.19,
                   scifact=76.41, nfcorpus=34.32, arguana=74.56, scidocs=20.44,
                   fiqa=49.54, trec_covid=75.75, touche2020=17.97, quora=88.57,
                   nq=56.10, dbpedia=41.39, hotpotqa=70.39, fever=93.98,
                   climate_fever=45.90, msmarco=39.93),
}
