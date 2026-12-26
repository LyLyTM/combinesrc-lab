"""Exact rational model of combining few-shot examples with an independent
source for retrieval.

Pool classes (target / competitor / background) live in Q^3.  Each class is
a mean vector plus an offset drawn from a fixed finite distribution: each
coordinate independently takes values -1, -1/2, 0, 1/2, 1 with weights
1, 4, 6, 4, 1 (total 16 per coordinate, 4096 per class).  The pool is the
full weighted census of that distribution, scaled per class, so every
precision below is an exact Fraction for a concrete finite pool.

Query: q(alpha) = (1-alpha) * m + alpha * s, where m is the example mean
(noisy estimate of the target mean) and s is the independent source
(biased toward the competitor).  Score of an item x is dot(q, x).
Precision@k is the expected fraction of target items in the top k under
uniform random tie-breaking, computed exactly from score groups.
"""
from fractions import Fraction as F
from itertools import product

VALS = [(F(-1), 1), (F(-1, 2), 4), (F(0), 6), (F(1, 2), 4), (F(1), 1)]
OFFSETS = [
    (tuple(v for v, _ in c), c[0][1] * c[1][1] * c[2][1])
    for c in product(VALS, repeat=3)
]
CLASS_TOTAL = sum(w for _, w in OFFSETS)  # 4096


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def mix(m, s, alpha):
    return tuple((1 - alpha) * m[i] + alpha * s[i] for i in range(3))


def estimation_error(q, mu_target):
    d = sub(q, mu_target)
    return dot(d, d)


def alpha_estimation_optimal(m, s, mu_target):
    """Exact minimiser of ||q(alpha) - mu_target||^2 over real alpha."""
    d = sub(s, m)
    return dot(sub(mu_target, m), d) / dot(d, d)


def score_groups(classes, q):
    """classes: list of (mean, scale, count_scale, is_target).

    Returns dict score -> [target_count, total_count] with Fraction counts.
    """
    g = {}
    for mu, sc, nscale, is_target in classes:
        base = dot(q, mu)
        for off, w in OFFSETS:
            score = base + sc * dot(q, off)
            entry = g.setdefault(score, [F(0), F(0)])
            entry[1] += w * nscale
            if is_target:
                entry[0] += w * nscale
    return g


def precision_at_k(groups, k):
    """Expected precision@k under uniform tie-breaking, exact."""
    # suffix counts: items strictly above each score
    scores = sorted(groups, reverse=True)
    above = {}
    running = F(0)
    for s in scores:
        above[s] = running
        running += groups[s][1]
    total = F(0)
    for s, (ct, call) in groups.items():
        if not ct:
            continue
        a = above[s]
        if a >= k:
            p = F(0)
        elif a + call <= k:
            p = F(1)
        else:
            p = F(k - a) / call
        total += ct * p
    return total / k


def pool_size(classes):
    return sum(CLASS_TOTAL * nscale for _, _, nscale, _ in classes)


def precision_curve(classes, m, s, alphas, k):
    return [precision_at_k(score_groups(classes, mix(m, s, a)), k)
            for a in alphas]


def alpha_grid(step=20):
    return [F(j, step) for j in range(step + 1)]


def argmax_alphas(alphas, values):
    best = max(values)
    return [a for a, v in zip(alphas, values) if v == best]


# Main configuration: reversal at the estimation-optimal weight.
MU_T = (F(1, 4), F(0), F(0))
MU_C = (F(0), F(1, 2), F(0))
MU_B = (F(0), F(0), F(0))
EXAMPLE_MEAN = (F(1, 4), F(0), F(1, 2))   # noise in +z (background dir.)
SOURCE = (F(1, 4), F(1, 2), F(0))         # bias in +y (competitor dir.)


def main_classes(n_competitor=F(1, 2)):
    return [
        (MU_T, F(1), F(1), True),
        (MU_C, F(1), n_competitor, False),
        (MU_B, F(1), F(1), False),
    ]
