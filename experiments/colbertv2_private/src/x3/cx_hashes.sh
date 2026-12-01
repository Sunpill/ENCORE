#!/bin/bash
# sha256 of every result file, record, script and registry copy of this job.
set -u
cd /encore/runs/colbert_x3_0930
{
  echo "# HASHES.txt - colbert_x3_0930 - $(date -Is)"
  echo "# sha256  path (relative to the job directory)"
  find results -type f \( -name '*.json' -o -name '*.md' -o -name '*.npz' -o -name '*.txt' \) | sort | xargs sha256sum
  sha256sum RECORD_ko.md
  find src -maxdepth 2 -type f \( -name '*.py' -o -name '*.sh' -o -name '*.txt' \) | sort | xargs sha256sum
  find work -maxdepth 2 -type f \( -name 'OFFSETS.json' -o -name 'chunk_offsets.npy' \) | sort | xargs sha256sum
  find work -mindepth 2 -maxdepth 2 -type d -name 'codec_r*' | sort | while read d; do sha256sum $d/codec.npz $d/CODEBOOK.json $d/CODEC_EXTRA.json $d/sample_doc_rows.npy 2>/dev/null; done
  sha256sum registry/*.md
} > HASHES.txt
wc -l HASHES.txt
