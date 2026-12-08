"""Independent finite state checks and numerical regression checks.

Run from the project root: python -m unittest discover -s tests -v
"""

import itertools
import math
import unittest

import numpy as np
from scipy.stats import binom

from src.beloved import (
    SharedMotifModel,
    collision_bound,
    complete_match_posterior,
    noisy_metrics,
    noisy_private_posterior,
    partial_pooling_posterior,
    pooled_noisy_posterior,
    sharp_collision_construction,
    wilson_interval,
)


def matrices(n, k):
    for bits in itertools.product([0, 1], repeat=n * k):
        yield np.asarray(bits, dtype=int).reshape(n, k)


def shared_likelihood(matrix, z, c, r):
    """Direct column likelihood, not the implementation's binomial mixture."""
    if not np.all(matrix[z] == 1):
        return 0.0
    n, k = matrix.shape
    answer = 1.0
    for j in range(k):
        rival_bits = np.delete(matrix[:, j], z)
        count = int(rival_bits.sum())
        answer *= c * int(np.all(rival_bits == 1)) + (1 - c) * r**count * (1 - r) ** (
            n - 1 - count
        )
    return answer


def noisy_likelihood(matrix, z, a, q):
    answer = 1.0
    for i, row in enumerate(matrix):
        p = a if i == z else q
        for bit in row:
            answer *= p if bit else 1 - p
    return answer


class ExactEnumerationTests(unittest.TestCase):
    def test_shared_private_posteriors_and_pooled_symmetry(self):
        n, k = 3, 2
        for c, r in [(0, 0.3), (0.2, 0.15), (0.4, 0), (0, 1), (1, 0)]:
            model = SharedMotifModel(n, k, c, r)
            observed = np.zeros(2**k)
            true = np.zeros(2**k)
            total = 0.0
            for matrix in matrices(n, k):
                joint = np.array(
                    [shared_likelihood(matrix, z, c, r) / n for z in range(n)]
                )
                evidence = joint.sum()
                total += evidence
                pattern = int(matrix[0] @ (2 ** np.arange(k)))
                observed[pattern] += evidence
                true[pattern] += joint[0]
                if evidence:
                    matching = np.all(matrix == 1, axis=1)
                    expected = matching / matching.sum()
                    np.testing.assert_allclose(joint / evidence, expected, atol=1e-13)
            self.assertAlmostEqual(total, 1)
            for pattern in range(2**k):
                if observed[pattern] > 0:
                    expected = model.private_posterior if pattern == 2**k - 1 else 0.0
                    self.assertAlmostEqual(true[pattern] / observed[pattern], expected)

    def test_shared_pmf_against_matrix_enumeration(self):
        for c, r in [(0, 0.3), (0.2, 0.15), (0.32, 0), (1, 0.5)]:
            model = SharedMotifModel(4, 2, c, r)
            expected = np.zeros(4)
            for matrix in matrices(4, 2):
                probability = shared_likelihood(matrix, 0, c, r)
                f = np.all(matrix[1:] == 1, axis=1).sum()
                expected[f] += probability
            np.testing.assert_allclose(model.false_claim_pmf(), expected, atol=1e-13)

    def test_partial_pooling_against_enumeration(self):
        n, k, q = 4, 2, 0.32
        # Histories 0 and 1 match, history 2 is a known mismatch. Row 3 hidden.
        weights = np.zeros(n)
        for matrix in matrices(n, k):
            if not (
                np.all(matrix[0] == 1)
                and np.all(matrix[1] == 1)
                and not np.all(matrix[2] == 1)
            ):
                continue
            weights += np.array(
                [shared_likelihood(matrix, z, 0, q) / n for z in range(n)]
            )
        posterior = weights / weights.sum()
        expected = partial_pooling_posterior(n, k, q, 2, 1)
        self.assertAlmostEqual(posterior[0], expected)
        self.assertAlmostEqual(posterior[1], expected)
        self.assertEqual(posterior[2], 0)
        self.assertGreater(posterior[3], 0)
        self.assertLess(expected, 0.5)

    def test_noisy_bayes_against_full_enumeration(self):
        n, k, a, q = 3, 2, 0.8, 0.3
        observed, true = np.zeros(k + 1), np.zeros(k + 1)
        for matrix in matrices(n, k):
            joint = np.array([noisy_likelihood(matrix, z, a, q) / n for z in range(n)])
            observed[matrix[0].sum()] += joint.sum()
            true[matrix[0].sum()] += joint[0]
            np.testing.assert_allclose(
                pooled_noisy_posterior(matrix, a, q), joint / joint.sum(), atol=1e-13
            )
        np.testing.assert_allclose(
            true / observed, noisy_private_posterior(n, k, a, q, np.arange(k + 1))
        )


class AnalyticalTests(unittest.TestCase):
    def test_reference_values(self):
        independent = SharedMotifModel(7, 4, 0, 0.32)
        correlated = SharedMotifModel(7, 4, 0.2, 0.15)
        self.assertAlmostEqual(
            independent.private_posterior, 0.9408093911141832, places=12
        )
        self.assertAlmostEqual(independent.tail(1), 0.06128817040881633, places=12)
        self.assertAlmostEqual(independent.expected_false, correlated.expected_false)
        self.assertGreater(correlated.tail(2) / independent.tail(2), 5.28)
        self.assertLess(correlated.tail(2) / independent.tail(2), 5.30)

    def test_moments_match_full_pmf(self):
        for n, k, c, r in [(1, 0, 0.2, 0.15), (7, 4, 0.2, 0.15), (11, 8, 0.3, 0.4)]:
            model = SharedMotifModel(n, k, c, r)
            f, pmf = np.arange(n), model.false_claim_pmf()
            self.assertAlmostEqual(pmf.sum(), 1)
            self.assertAlmostEqual(np.dot(f, pmf), model.expected_false)
            self.assertAlmostEqual(
                np.dot((f - model.expected_false) ** 2, pmf), model.variance_false
            )
            for j in range(4):
                falling = np.array(
                    [
                        math.prod(range(max(0, x - j + 1), x + 1)) if x >= j else 0
                        for x in f
                    ],
                    dtype=float,
                )
                if j == 0:
                    falling[:] = 1
                self.assertAlmostEqual(np.dot(falling, pmf), model.factorial_moment(j))

    def test_fixed_marginal_convex_order_consequences(self):
        for n, k, q, c in [(7, 4, 0.32, 0.2), (20, 3, 0.7, 0.4), (8, 6, 0.5, 0.5)]:
            ind = SharedMotifModel.fixed_marginal(n, k, q, 0)
            cor = SharedMotifModel.fixed_marginal(n, k, q, c)
            self.assertAlmostEqual(ind.private_posterior, cor.private_posterior)
            self.assertAlmostEqual(ind.expected_false, cor.expected_false)
            self.assertLessEqual(cor.tail(1), ind.tail(1) + 1e-13)
            self.assertGreaterEqual(cor.variance_false, ind.variance_false - 1e-13)
            self.assertLessEqual(cor.pooled_entropy(), ind.pooled_entropy() + 1e-13)

    def test_two_claim_tail_is_not_monotone_in_dependence(self):
        independent = SharedMotifModel.fixed_marginal(7, 1, 0.8, 0)
        correlated = SharedMotifModel.fixed_marginal(7, 1, 0.8, 0.8)
        self.assertLess(correlated.tail(2), independent.tail(2))

    def test_independent_noisy_budget(self):
        for n, k, a, q, tau in itertools.product(
            [2, 7, 20], [1, 4, 12], [0.32, 0.65, 0.95, 1], [0.1, 0.32], [0.5, 0.9, 0.95]
        ):
            stats = noisy_metrics(n, k, a, q, tau)
            self.assertLessEqual(
                stats["expected_false_claims"], stats["calibration_budget"] + 1e-12
            )
            self.assertLessEqual(
                stats["prob_two_false"], collision_bound(tau, 2) + 1e-12
            )

    def test_noisy_calibration_identity(self):
        for n, k, a, q in [
            (7, 8, 0.8, 0.32),
            (7, 4, 1, 0.32),
            (7, 5, 0.32, 0.32),
            (7, 4, 0, 0),
        ]:
            h = np.arange(k + 1)
            target, rival = binom.pmf(h, k, a), binom.pmf(h, k, q)
            evidence = target / n + (n - 1) * rival / n
            b = noisy_private_posterior(n, k, a, q, h)
            mask = evidence > 0
            np.testing.assert_allclose(
                b[mask] * evidence[mask], target[mask] / n, atol=1e-13
            )
            self.assertAlmostEqual(np.dot(b[mask], evidence[mask]), 1 / n)

    def test_noiseless_limit(self):
        for n, k, q in [(7, 4, 0.32), (10, 2, 0.7), (2, 0, 0.3)]:
            self.assertAlmostEqual(
                noisy_private_posterior(n, k, 1, q, k),
                complete_match_posterior(n, k, q),
            )
        matrix = np.array([[1, 1], [0, 1], [1, 1]])
        np.testing.assert_allclose(
            pooled_noisy_posterior(matrix, 1, 0.32), [0.5, 0, 0.5]
        )

    def test_pooled_gibbs_form(self):
        matrix = np.array([[1, 1, 1], [0, 1, 0], [1, 1, 0]])
        a, q, pi = 0.85, 0.3, np.array([0.1, 0.6, 0.3])
        h = matrix.sum(axis=1)
        score = np.log(pi) + h * np.log(a / q) + (3 - h) * np.log((1 - a) / (1 - q))
        w = np.exp(score - score.max())
        w /= w.sum()
        np.testing.assert_allclose(pooled_noisy_posterior(matrix, a, q, pi), w)

    def test_sharp_bound_construction(self):
        for m, tau in itertools.product([1, 2, 6], [0.1, 0.5, 0.9, 0.95, 0.99, 1]):
            sharp = sharp_collision_construction(tau, m)
            self.assertGreaterEqual(sharp["matching_posterior"] + 1e-14, tau)
            self.assertAlmostEqual(sharp["prob_m_false"], collision_bound(tau, m))
            model = SharedMotifModel(m + 1, 1, sharp["common_event_probability"], 0)
            self.assertAlmostEqual(model.private_posterior, sharp["matching_posterior"])
            self.assertAlmostEqual(model.tail(m), collision_bound(tau, m))

    def test_boundaries(self):
        for n, k, c, r, expected in [
            (7, 4, 0, 0, 0),
            (7, 4, 0, 1, 6),
            (7, 4, 1, 0, 6),
            (7, 0, 0, 0.3, 6),
            (1, 4, 0.2, 0.15, 0),
        ]:
            model = SharedMotifModel(n, k, c, r)
            self.assertAlmostEqual(model.false_claim_pmf()[expected], 1)
            self.assertAlmostEqual(model.tail(1), float(expected >= 1))
        self.assertTrue(np.isnan(noisy_private_posterior(7, 4, 0, 0, 1)))
        with self.assertRaises(ValueError):
            pooled_noisy_posterior(np.zeros((3, 2), int), 1, 0.3)
        np.testing.assert_allclose(
            pooled_noisy_posterior(np.array([[1, 1], [0, 0]]), 1, 0), [1, 0]
        )

    def test_invalid_inputs(self):
        for n, k, c, r in [
            (0, 4, 0.2, 0.15),
            (7, -1, 0.2, 0.15),
            (7, 4, 1.1, 0.15),
            (7, 4, 0.2, float("nan")),
        ]:
            with self.assertRaises(ValueError):
                SharedMotifModel(n, k, c, r)
        with self.assertRaises(ValueError):
            SharedMotifModel.fixed_marginal(7, 4, 0.32, 0.4)

    def test_large_population_tail_and_numeric_stability(self):
        k, q = 60, 0.32
        n = round(q ** (-k))
        independent = SharedMotifModel(n + 1, k, 0, q)
        correlated = SharedMotifModel.fixed_marginal(n + 1, k, q, 0.2)
        self.assertAlmostEqual(independent.tail(1), 1 - math.exp(-1), places=12)
        self.assertLess(correlated.tail(1), independent.tail(1))
        self.assertTrue(
            np.isfinite(noisy_private_posterior(10**8, 10000, 0.99, 0.01, 9999))
        )


class MonteCarloTests(unittest.TestCase):
    def test_direct_simulation_matches_exact_and_is_reproducible(self):
        for c, r, seed in [(0, 0.32, 1729), (0.2, 0.15, 1730)]:
            model = SharedMotifModel(7, 4, c, r)
            values = model.sample_false_counts(100000, seed)
            for minimum in [1, 2]:
                exact = model.tail(minimum)
                measured = np.mean(values >= minimum)
                se = math.sqrt(exact * (1 - exact) / len(values))
                self.assertLess(abs(measured - exact), 6 * se + 1 / len(values))
            np.testing.assert_array_equal(
                model.sample_false_counts(123, seed),
                model.sample_false_counts(123, seed),
            )

    def test_wilson_interval(self):
        low, high = wilson_interval(50, 100)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertAlmostEqual(low, 1 - high)
        low, high = wilson_interval(0, 100)
        self.assertEqual(low, 0)
        self.assertGreater(high, 0)


if __name__ == "__main__":
    unittest.main()
