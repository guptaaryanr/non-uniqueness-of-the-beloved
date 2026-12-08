"""Exact and simulated planted cue models.

This module models attribution to one intended autobiographical source, not the
meaning or aesthetic quality of poetry.  All numerical data are synthetic.

Information sets are part of the model.  A private reader observes only its own
binary cue match vector.  In ``SharedMotifModel`` the common/idiosyncratic cue
indicator is latent to the reader.  Publishing that indicator changes the
posterior.  A pooled observer sees the full match matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
from scipy.special import logsumexp, xlogy, xlog1py
from scipy.stats import binom, norm


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _probability(value: float, name: str) -> float:
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")
    return float(value)


def complete_match_posterior(n_people: int, n_cues: int, q: float) -> float:
    """Private posterior given complete matching, under uniform candidate priors.

    The target matches surely, whereas a specified rival matches all k cues
    with probability q**k.  Cross reader dependence is allowed provided these
    single reader likelihoods remain unchanged.
    """
    n_people = _integer(n_people, "n_people", 1)
    n_cues = _integer(n_cues, "n_cues")
    q = _probability(q, "q")
    return 1.0 / (1.0 + (n_people - 1) * q**n_cues)


def partial_pooling_posterior(
    n_people: int, n_cues: int, q: float, n_matchers: int, n_excluded: int = 0
) -> float:
    """Posterior for each of h disclosed matchers in the INDEPENDENT model.

    Exactly h complete matching rows and ell nonmatching rows are disclosed;
    the remaining N-h-ell rows are unobserved.  This is not a formula for the
    shared motif model.  At q=0 multiple disclosed matchers are impossible.
    """
    n_people = _integer(n_people, "n_people", 1)
    n_cues = _integer(n_cues, "n_cues")
    n_matchers = _integer(n_matchers, "n_matchers", 1)
    n_excluded = _integer(n_excluded, "n_excluded")
    q = _probability(q, "q")
    if n_matchers + n_excluded > n_people:
        raise ValueError("Disclosed rows exceed the candidate population")
    if q**n_cues == 0 and n_matchers > 1:
        raise ValueError("Multiple matchers have zero probability at q**k=0")
    if q**n_cues == 1 and n_excluded:
        raise ValueError("Excluded rows have zero probability at q**k=1")
    return 1.0 / (n_matchers + (n_people - n_matchers - n_excluded) * q**n_cues)


@dataclass(frozen=True)
class SharedMotifModel:
    """A planted target plus correlated rival cue matches.

    For each of k cues independently, C_j~Bernoulli(c).  If C_j=1 every
    candidate matches; otherwise the target matches and each rival independently
    matches with probability r.  The target label is uniform and unknown.
    """

    n_people: int
    n_cues: int
    common_rate: float
    idio_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_people", _integer(self.n_people, "n_people", 1))
        object.__setattr__(self, "n_cues", _integer(self.n_cues, "n_cues"))
        object.__setattr__(
            self, "common_rate", _probability(self.common_rate, "common_rate")
        )
        object.__setattr__(self, "idio_rate", _probability(self.idio_rate, "idio_rate"))

    @classmethod
    def fixed_marginal(
        cls, n_people: int, n_cues: int, q: float, common_rate: float
    ) -> "SharedMotifModel":
        """Keep q=c+(1-c)r fixed while changing common cue dependence."""
        q = _probability(q, "q")
        c = _probability(common_rate, "common_rate")
        if c > q:
            raise ValueError("At fixed q, common_rate cannot exceed q")
        r = (q - c) / (1 - c) if c < 1 else 0.0
        return cls(n_people, n_cues, c, r)

    @property
    def n_rivals(self) -> int:
        return self.n_people - 1

    @property
    def marginal_match(self) -> float:
        return self.common_rate + (1 - self.common_rate) * self.idio_rate

    @property
    def private_posterior(self) -> float:
        return complete_match_posterior(self.n_people, self.n_cues, self.marginal_match)

    def false_claim_pmf(self) -> np.ndarray:
        """Distribution of rival COMPLETE MATCHERS (claims only if b>=tau).

        With G~Bin(k,c), F|G=g~Bin(N-1,r**(k-g)).  At k=0, F=N-1.
        """
        counts = np.arange(self.n_people)
        g = np.arange(self.n_cues + 1)
        weights = binom.pmf(g, self.n_cues, self.common_rate)
        p = self.idio_rate ** (self.n_cues - g)
        pmf = np.sum(
            weights[:, None] * binom.pmf(counts[None, :], self.n_rivals, p[:, None]),
            axis=0,
        )
        pmf /= pmf.sum()  # numerical normalization, not a model adjustment
        return pmf

    def tail(self, minimum: int) -> float:
        minimum = _integer(minimum, "minimum")
        if minimum == 0:
            return 1.0
        if minimum > self.n_rivals:
            return 0.0
        g = np.arange(self.n_cues + 1)
        if minimum == 1:
            # Avoid catastrophic cancellation at small p and support enormous
            # candidate counts in the asymptotic experiments without a PMF.
            p = self.idio_rate ** (self.n_cues - g)
            with np.errstate(divide="ignore", invalid="ignore"):
                conditional = -np.expm1(float(self.n_rivals) * np.log1p(-p))
            return float(
                np.dot(binom.pmf(g, self.n_cues, self.common_rate), conditional)
            )
        return float(
            np.dot(
                binom.pmf(g, self.n_cues, self.common_rate),
                binom.sf(
                    minimum - 1, self.n_rivals, self.idio_rate ** (self.n_cues - g)
                ),
            )
        )

    def factorial_moment(self, order: int) -> float:
        order = _integer(order, "order")
        if order > self.n_rivals:
            return 0.0
        falling = math.prod(range(self.n_rivals - order + 1, self.n_rivals + 1))
        joint = self.common_rate + (1 - self.common_rate) * self.idio_rate**order
        return float(falling * joint**self.n_cues)

    @property
    def expected_false(self) -> float:
        return self.n_rivals * self.marginal_match**self.n_cues

    @property
    def variance_false(self) -> float:
        mean = self.expected_false
        return self.factorial_moment(2) + mean - mean**2

    def pooled_entropy(self) -> float:
        """Expected posterior Shannon entropy after ALL histories are pooled.

        In this exchangeable noiseless model the target is uniform among 1+F
        complete matchers, hence H=log2(1+F), including under correlation.
        """
        return float(
            np.dot(self.false_claim_pmf(), np.log2(1 + np.arange(self.n_people)))
        )

    def sample_false_counts(
        self, trials: int, seed: int, batch_size: int = 20_000
    ) -> np.ndarray:
        """Direct cue level simulation, independent of the mixture PMF routine.

        The target can be fixed to row zero by exchangeability.  Draw all
        C_j and every rival's per cue Bernoulli match; count rows matching all
        cues.  No binomial draw for F or G is used.
        """
        trials = _integer(trials, "trials", 1)
        batch_size = _integer(batch_size, "batch_size", 1)
        rng = np.random.default_rng(seed)
        out = np.empty(trials, dtype=np.int64)
        for start in range(0, trials, batch_size):
            stop = min(start + batch_size, trials)
            size = stop - start
            common = rng.random((size, self.n_cues)) < self.common_rate
            individual = rng.random((size, self.n_rivals, self.n_cues)) < self.idio_rate
            matches = individual | common[:, None, :]
            out[start:stop] = np.count_nonzero(np.all(matches, axis=2), axis=1)
        return out


def wilson_interval(
    successes: int, trials: int, level: float = 0.95
) -> tuple[float, float]:
    """Two sided Wilson score interval for a Bernoulli Monte Carlo estimate."""
    trials = _integer(trials, "trials", 1)
    successes = _integer(successes, "successes")
    if successes > trials or not 0 < level < 1:
        raise ValueError("Invalid success count or confidence level")
    p = successes / trials
    z = float(norm.ppf((1 + level) / 2))
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2)) / denominator
    low = 0.0 if successes == 0 else max(0.0, center - half)
    high = 1.0 if successes == trials else min(1.0, center + half)
    return low, high


def _log_sequence_probability(h: np.ndarray, k: int, p: float) -> np.ndarray:
    return xlogy(h, p) + xlog1py(k - h, -p)


def noisy_private_posterior(
    n_people: int,
    n_cues: int,
    target_match: float,
    rival_match: float,
    n_matches: int | Iterable[int] | np.ndarray,
    prior: float | None = None,
) -> np.ndarray | float:
    """Posterior given h matches when target and rival cues are Bernoulli.

    All cues and readers are independent conditional on target identity.
    ``prior`` is the focal reader's prior probability of being the target.
    Impossible observations return NaN; callers must omit their zero mass.
    """
    n_people = _integer(n_people, "n_people", 1)
    n_cues = _integer(n_cues, "n_cues")
    a = _probability(target_match, "target_match")
    q = _probability(rival_match, "rival_match")
    pi = 1 / n_people if prior is None else _probability(prior, "prior")
    h = np.asarray(n_matches)
    if np.any(h < 0) or np.any(h > n_cues) or np.any(h != np.floor(h)):
        raise ValueError("n_matches must contain integers from 0 to n_cues")
    with np.errstate(divide="ignore", invalid="ignore"):
        lt = np.log(pi) + _log_sequence_probability(h, n_cues, a)
        lf = np.log1p(-pi) + _log_sequence_probability(h, n_cues, q)
        denominator = np.logaddexp(lt, lf)
        answer = np.where(np.isfinite(denominator), np.exp(lt - denominator), np.nan)
    return float(answer) if h.ndim == 0 else answer


def noisy_metrics(
    n_people: int, n_cues: int, a: float, q: float, threshold: float
) -> dict[str, float]:
    """Exact private claim performance and the calibration budget.

    In this independent model T~Bernoulli(TPR), F~Bin(N-1,FPR), and T and F
    are independent conditional on Z.  This does not apply to shared motifs.
    """
    threshold = _probability(threshold, "threshold")
    if threshold == 0:
        raise ValueError("threshold must be positive")
    h = np.arange(n_cues + 1)
    b = noisy_private_posterior(n_people, n_cues, a, q, h)
    claims = b >= threshold - 1e-14
    target_pmf, rival_pmf = binom.pmf(h, n_cues, a), binom.pmf(h, n_cues, q)
    tpr = float(np.clip(target_pmf[claims].sum(), 0, 1))
    fpr = float(np.clip(rival_pmf[claims].sum(), 0, 1))
    mean_false = (n_people - 1) * fpr
    return {
        "n_people": int(n_people),
        "n_cues": int(n_cues),
        "target_match": float(a),
        "rival_match": float(q),
        "threshold": float(threshold),
        "true_claim_probability": tpr,
        "rival_claim_probability": fpr,
        "expected_false_claims": mean_false,
        "prob_any_false": float(binom.sf(0, n_people - 1, fpr)),
        "prob_two_false": float(binom.sf(1, n_people - 1, fpr)),
        "calibration_budget": ((1 - threshold) / threshold) * tpr,
        "maximum_posterior": float(np.nanmax(b)),
    }


def pooled_noisy_posterior(
    match_matrix: np.ndarray, a: float, q: float, priors: np.ndarray | None = None
) -> np.ndarray:
    """Bayesian posterior given all rows of a noisy match matrix.

    Uses complete candidate log likelihoods, avoiding undefined infinity minus
    infinity at a or q in {0,1}.  For interior a,q this equals the Gibbs weights
    exp(score_i) with score_i=log(pi_i)+sum_j log[P(M_ij|target)/P(M_ij|rival)].
    """
    matrix = np.asarray(match_matrix)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or np.any((matrix != 0) & (matrix != 1)):
        raise ValueError("match_matrix must be a nonempty binary N by k matrix")
    a, q = _probability(a, "a"), _probability(q, "q")
    n, k = matrix.shape
    pi = np.full(n, 1 / n) if priors is None else np.asarray(priors, dtype=float)
    if (
        pi.shape != (n,)
        or np.any(pi < 0)
        or not np.all(np.isfinite(pi))
        or not np.isclose(pi.sum(), 1)
    ):
        raise ValueError("priors must be a probability vector of length N")
    h = matrix.sum(axis=1)
    true_ll, false_ll = _log_sequence_probability(h, k, a), _log_sequence_probability(
        h, k, q
    )
    with np.errstate(divide="ignore"):
        joint = np.array(
            [
                np.log(pi[i]) + true_ll[i] + false_ll[np.arange(n) != i].sum()
                for i in range(n)
            ]
        )
    if not np.any(np.isfinite(joint)):
        raise ValueError(
            "The observed matrix has zero probability under every candidate"
        )
    return np.exp(joint - logsumexp(joint))


def collision_bound(threshold: float, minimum_false: int = 1) -> float:
    """Distribution free upper bound for calibrated private claims at level tau."""
    threshold = _probability(threshold, "threshold")
    minimum_false = _integer(minimum_false, "minimum_false", 1)
    if threshold == 0:
        return 1.0
    return min(1.0, (1 - threshold) / (threshold * minimum_false))


def sharp_collision_construction(
    threshold: float, minimum_false: int
) -> dict[str, float]:
    """Mixture attaining the nontrivial tail bound.

    N=m+1 and uniform Z.  With probability w all rows match, otherwise only
    the target matches.  Each reader sees its own bit.  If tau>=1/(m+1),
    w=(1-tau)/(m*tau), the private posterior of a matching row is exactly tau,
    and Pr(F_tau>=m)=w.  For smaller tau the trivial bound one is attained by
    an all match experiment, with posterior 1/(m+1)>=tau.
    """
    threshold = _probability(threshold, "threshold")
    minimum_false = _integer(minimum_false, "minimum_false", 1)
    if threshold == 0:
        weight = 1.0
    else:
        weight = min(1.0, (1 - threshold) / (threshold * minimum_false))
    posterior = 1 / (1 + minimum_false * weight)
    return {
        "n_people": minimum_false + 1,
        "common_event_probability": weight,
        "matching_posterior": posterior,
        "prob_m_false": weight,
    }
