import argparse
import json
import os
from pathlib import Path
from run_actor_bench import compile_binary, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.sched_setaffinity(0, {69})
    os.nice(10)
    binary = compile_binary(args.out)
    (args.out/'COMPLETE.json').write_text(json.dumps(dict(status='PASS',
        binary=str(binary), binary_sha256=sha(binary),
        scope='Compile/link only; correctness and timing gates remain queued.'), indent=2))


if __name__ == '__main__':
    main()
