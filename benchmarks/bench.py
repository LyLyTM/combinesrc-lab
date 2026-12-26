"""Benchmark tables for combinesrc-lab (exact Fractions, printed decimal)."""
import sys
import time
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from combinesrc.core import (
    MU_T, MU_C, MU_B, EXAMPLE_MEAN as M, SOURCE as S,
    alpha_estimation_optimal, alpha_grid, argmax_alphas, estimation_error,
    main_classes, mix, pool_size, precision_at_k, precision_curve,
    score_groups,
)

AE = alpha_estimation_optimal(M, S, MU_T)
GRID = alpha_grid(20)


def p_at(classes, alpha, k, m=M, s=S):
    return precision_at_k(score_groups(classes, mix(m, s, alpha)), k)


def table1():
    print("== 1. Estimation error ||q(alpha)-mu_T||^2 ==")
    for a in GRID[::2]:
        print(f"  alpha={float(a):.2f}  err={float(estimation_error(mix(M, S, a), MU_T)):.4f}")
    print(f"  alpha_est={AE} err={estimation_error(mix(M, S, AE), MU_T)}"
          f"  (examples {estimation_error(M, MU_T)}, source {estimation_error(S, MU_T)})")


def table2():
    classes = main_classes()
    print(f"== 2. Precision@k vs alpha (pool N={pool_size(classes)}) ==")
    for k in (50, 100, 250, 500, 1000, 2500):
        row = precision_curve(classes, M, S, GRID[::2], k)
        print(f"  k={k:5d} " + " ".join(f"{float(v):.3f}" for v in row))
    for k in (50, 500):
        print(f"  k={k}: P(0)={float(p_at(classes, F(0), k)):.4f}"
              f" P(alpha_est)={float(p_at(classes, AE, k)):.4f}"
              f" P(1)={float(p_at(classes, F(1), k)):.4f}")


def table3():
    classes = main_classes()
    print("== 3. Precision-optimal alpha by list length k ==")
    for k in (10, 25, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000,
              1500, 2500, 5000):
        vals = precision_curve(classes, M, S, GRID, k)
        am = argmax_alphas(GRID, vals)
        print(f"  k={k:5d} frac={k / float(pool_size(classes)):.4f}"
              f" alpha* in [{float(am[0]):.2f},{float(am[-1]):.2f}]"
              f" P*={float(max(vals)):.4f} P(0)={float(vals[0]):.4f}"
              f" P(ae)={float(p_at(classes, AE, k)):.4f}")


def census_configs():
    for a in (F(1, 4), F(1, 2)):
        for b in (F(1, 2), F(1)):
            for mz in (F(1, 2), F(1)):
                for sy in (F(1, 4), F(1, 2)):
                    for cx in (F(0), F(1, 4)):
                        yield a, b, mz, sy, cx


def config_parts(a, b, mz, sy, cx):
    mu_t = (a, F(0), F(0))
    classes = [(mu_t, F(1), F(1), True),
               ((cx, b, F(0)), F(1), F(1, 2), False),
               (MU_B, F(1), F(1), False)]
    return mu_t, classes, (a, F(0), mz), (a, sy, F(0))


def table4():
    print("== 4. Census: is alpha*_prec(k) nondecreasing in k? ==")
    ks = [10, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2500, 5000]
    viol_min = viol_max = configs = 0
    for cfg in census_configs():
        mu_t, classes, m, s = config_parts(*cfg)
        mins, maxs = [], []
        for k in ks:
            am = argmax_alphas(GRID, precision_curve(classes, m, s, GRID, k))
            mins.append(am[0]); maxs.append(am[-1])
        configs += 1
        if any(mins[i] > mins[i + 1] for i in range(len(ks) - 1)):
            viol_min += 1
        if any(maxs[i] > maxs[i + 1] for i in range(len(ks) - 1)):
            viol_max += 1
    print(f"  {configs} configs x {len(ks)} k values: "
          f"min-argmax violations {viol_min}, max-argmax violations {viol_max}")


def table5():
    print("== 5. Ablation: remove competitor vs remove same # background ==")
    full = main_classes()
    no_comp = [(MU_T, F(1), F(1), True), (MU_B, F(1), F(1), False)]
    comp_as_bg = [(MU_T, F(1), F(1), True), (MU_B, F(1), F(3, 2), False)]
    less_bg = [(MU_T, F(1), F(1), True), (MU_C, F(1), F(1, 2), False),
               (MU_B, F(1), F(1, 2), False)]
    for name, classes in (("full", full), ("competitor removed", no_comp),
                          ("competitor->background", comp_as_bg),
                          ("background halved", less_bg)):
        for k in (50, 500):
            d = p_at(classes, AE, k) - p_at(classes, F(0), k)
            print(f"  {name:24s} N={int(pool_size(classes)):6d} k={k:4d}"
                  f" P(0)={float(p_at(classes, F(0), k)):.4f}"
                  f" P(ae)={float(p_at(classes, AE, k)):.4f} delta={float(d):+.4f}")


def table6():
    print("== 6. Competitor pool size sweep ==")
    for nc in (F(0), F(1, 8), F(1, 4), F(1, 2), F(1), F(2)):
        classes = main_classes(nc)
        d50 = p_at(classes, AE, 50) - p_at(classes, F(0), 50)
        d500 = p_at(classes, AE, 500) - p_at(classes, F(0), 500)
        print(f"  nC scale={float(nc):.3f} N={int(pool_size(classes)):6d}"
              f" delta@50={float(d50):+.4f} delta@500={float(d500):+.4f}")


def table7():
    print("== 7. Source bias sy sweep (source=(1/4,sy,0)) ==")
    classes = main_classes()
    for sy in (F(0), F(1, 8), F(1, 4), F(1, 2), F(3, 4), F(1)):
        s = (F(1, 4), sy, F(0))
        ae = alpha_estimation_optimal(M, s, MU_T)
        err = estimation_error(mix(M, s, ae), MU_T)
        d50 = p_at(classes, ae, 50, s=s) - p_at(classes, F(0), 50, s=s)
        d500 = p_at(classes, ae, 500, s=s) - p_at(classes, F(0), 500, s=s)
        print(f"  sy={float(sy):.3f} alpha_est={float(ae):.3f} err*={float(err):.4f}"
              f" delta@50={float(d50):+.4f} delta@500={float(d500):+.4f}")


def table8():
    print("== 8. Example noise mz sweep (m=(1/4,0,mz), fewer examples = larger mz) ==")
    classes = main_classes()
    for mz in (F(1, 8), F(1, 4), F(1, 2), F(3, 4), F(1), F(3, 2)):
        m = (F(1, 4), F(0), mz)
        ae = alpha_estimation_optimal(m, S, MU_T)
        err = estimation_error(mix(m, S, ae), MU_T)
        d50 = p_at(classes, ae, 50, m=m) - p_at(classes, F(0), 50, m=m)
        d500 = p_at(classes, ae, 500, m=m) - p_at(classes, F(0), 500, m=m)
        print(f"  mz={float(mz):.3f} alpha_est={float(ae):.3f} err*={float(err):.4f}"
              f" delta@50={float(d50):+.4f} delta@500={float(d500):+.4f}")


def table9():
    print("== 9. Census sign patterns at alpha_est (k=50 vs k=500) ==")
    counts = {"reversal(-,+)": 0, "both gain": 0, "both loss": 0,
              "opposite(+,-)": 0, "tie involved": 0}
    for cfg in census_configs():
        mu_t, classes, m, s = config_parts(*cfg)
        ae = alpha_estimation_optimal(m, s, mu_t)
        d50 = p_at(classes, ae, 50, m=m, s=s) - p_at(classes, F(0), 50, m=m, s=s)
        d500 = p_at(classes, ae, 500, m=m, s=s) - p_at(classes, F(0), 500, m=m, s=s)
        if d50 == 0 or d500 == 0:
            counts["tie involved"] += 1
        elif d50 < 0 < d500:
            counts["reversal(-,+)"] += 1
        elif d50 > 0 and d500 > 0:
            counts["both gain"] += 1
        elif d50 < 0 and d500 < 0:
            counts["both loss"] += 1
        else:
            counts["opposite(+,-)"] += 1
    for name, c in counts.items():
        print(f"  {name:16s} {c}/32")


def table10():
    classes = main_classes()
    print("== 10. Middle regime: smaller weight beats both inputs ==")
    for k in (100, 150, 200, 250, 300, 400):
        vals = precision_curve(classes, M, S, GRID, k)
        am = argmax_alphas(GRID, vals)
        print(f"  k={k:4d} alpha*={float(am[0]):.2f} P*={float(max(vals)):.4f}"
              f" P(0)={float(vals[0]):.4f} P(ae)={float(p_at(classes, AE, k)):.4f}"
              f" gain over best input={float(max(vals) - max(vals[0], p_at(classes, AE, k))):+.4f}")


if __name__ == "__main__":
    t0 = time.time()
    for fn in (table1, table2, table3, table4, table5, table6, table7,
               table8, table9, table10):
        fn()
    print(f"total {time.time() - t0:.1f}s")
