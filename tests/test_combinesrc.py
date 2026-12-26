import sys
import unittest
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from combinesrc.core import (
    CLASS_TOTAL, EXAMPLE_MEAN as M, MU_B, MU_C, MU_T, SOURCE as S,
    alpha_estimation_optimal, alpha_grid, argmax_alphas, estimation_error,
    main_classes, mix, pool_size, precision_at_k, precision_curve,
    score_groups,
)

AE = alpha_estimation_optimal(M, S, MU_T)


def p_at(classes, alpha, k):
    return precision_at_k(score_groups(classes, mix(M, S, alpha)), k)


class TestEstimation(unittest.TestCase):
    def test_alpha_est_exact(self):
        self.assertEqual(AE, F(1, 2))

    def test_error_quadratic_identity(self):
        for a in (F(0), F(1, 5), F(1, 2), F(4, 5), F(1)):
            self.assertEqual(estimation_error(mix(M, S, a), MU_T),
                             F(1, 8) + (a - F(1, 2)) ** 2 / 2)

    def test_combining_halves_error(self):
        self.assertEqual(estimation_error(M, MU_T), F(1, 4))
        self.assertEqual(estimation_error(S, MU_T), F(1, 4))
        self.assertEqual(estimation_error(mix(M, S, AE), MU_T), F(1, 8))


class TestPrecisionFormula(unittest.TestCase):
    def test_tie_formula_vs_brute_force(self):
        # items: (score, is_target); enumerate all tie-breaking orders
        items = [(F(3), True), (F(2), True), (F(2), False),
                 (F(2), True), (F(1), False), (F(0), True)]
        groups = {}
        for score, is_t in items:
            e = groups.setdefault(score, [F(0), F(0)])
            e[1] += 1
            if is_t:
                e[0] += 1
        for k in range(1, len(items) + 1):
            brute = F(0)
            orders = list(permutations(range(len(items))))
            for order in orders:
                ranked = sorted(order, key=lambda i: -items[i][0])
                brute += F(sum(1 for i in ranked[:k] if items[i][1]), k)
            self.assertEqual(precision_at_k(groups, k), brute / len(orders))

    def test_group_counts(self):
        classes = main_classes()
        groups = score_groups(classes, mix(M, S, AE))
        self.assertEqual(sum(v[1] for v in groups.values()), pool_size(classes))
        self.assertEqual(sum(v[0] for v in groups.values()), F(CLASS_TOTAL))
        self.assertEqual(pool_size(classes), F(10240))

    def test_precision_bounds(self):
        classes = main_classes()
        for k in (10, 50, 500, 5000):
            p = p_at(classes, AE, k)
            self.assertTrue(F(0) <= p <= F(1))


class TestReversal(unittest.TestCase):
    def test_reversal_exact_values(self):
        classes = main_classes()
        self.assertEqual(p_at(classes, F(0), 50), F(13, 25))
        self.assertEqual(p_at(classes, AE, 50), F(13, 50))
        self.assertEqual(p_at(classes, F(0), 500), F(12, 25))
        self.assertEqual(p_at(classes, AE, 500), F(543, 1000))

    def test_alpha_star_at_k500_is_estimation_optimal(self):
        grid = alpha_grid(20)
        vals = precision_curve(main_classes(), M, S, grid, 500)
        self.assertEqual(argmax_alphas(grid, vals), [F(1, 2)])

    def test_middle_regime_smaller_weight_beats_both(self):
        grid = alpha_grid(20)
        vals = precision_curve(main_classes(), M, S, grid, 200)
        self.assertEqual(argmax_alphas(grid, vals)[0], F(1, 10))
        self.assertGreater(max(vals), vals[0])
        self.assertGreater(max(vals), p_at(main_classes(), AE, 200))


class TestAblation(unittest.TestCase):
    def test_competitor_to_background_flips_sign(self):
        comp_as_bg = [(MU_T, F(1), F(1), True), (MU_B, F(1), F(3, 2), False)]
        self.assertGreater(p_at(comp_as_bg, AE, 50), p_at(comp_as_bg, F(0), 50))

    def test_halving_background_keeps_loss(self):
        less_bg = [(MU_T, F(1), F(1), True), (MU_C, F(1), F(1, 2), False),
                   (MU_B, F(1), F(1, 2), False)]
        self.assertLess(p_at(less_bg, AE, 50), p_at(less_bg, F(0), 50))

    def test_no_competitor_no_loss(self):
        classes = main_classes(F(0))
        self.assertGreater(p_at(classes, AE, 50), p_at(classes, F(0), 50))
        self.assertGreater(p_at(classes, AE, 500), p_at(classes, F(0), 500))


if __name__ == "__main__":
    unittest.main()
