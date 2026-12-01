"""Failure probability of placing B indices into ceil(1.5B) buckets with three hash choices each,
one index per bucket, by maximum bipartite matching (what the client runs). Hashes are independent
uniform draws with replacement (two of an index's three choices may coincide), as in the implementation."""
import random, sys, time

def has_perfect_matching(choices, nb):
    # Hopcroft-Karp is overkill for B<=128; simple augmenting paths.
    match_bucket = [-1] * nb
    def try_assign(i, seen):
        for b in choices[i]:
            if not seen[b]:
                seen[b] = True
                if match_bucket[b] == -1 or try_assign(match_bucket[b], seen):
                    match_bucket[b] = i
                    return True
        return False
    for i in range(len(choices)):
        if not try_assign(i, [False] * nb):
            return False
    return True

def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20260923
    rng = random.Random(seed)
    for B in (10, 32, 128):
        nb = -(-3 * B // 2)
        fails = 0
        t0 = time.time()
        for _ in range(trials):
            choices = [(rng.randrange(nb), rng.randrange(nb), rng.randrange(nb)) for _ in range(B)]
            if not has_perfect_matching(choices, nb):
                fails += 1
        rate = fails / trials
        # rule of three / Wilson-style rough 95% upper bound
        upper = (fails + 1.96 * (fails ** 0.5) + 3) / trials
        print(f"B={B:4d} buckets={nb:4d} trials={trials} failures={fails} delta={rate:.2e} (95% upper ~{upper:.1e}) [{time.time()-t0:.0f}s]", flush=True)

if __name__ == "__main__":
    main()
