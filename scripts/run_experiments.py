#!/usr/bin/env python3
"""Recreate every computational table and plot used by the manuscript.

Usage (from the project root):
    python scripts/run_experiments.py
    python -m unittest discover -s tests -v

Default Monte Carlo: 5 seeds x 100,000 synthetic poems for each of two models.
All other experiments are exact finite sums or analytical formulae.  No human
data, language model judgments, real romantic histories, or outside downloads
are used.  Numerical and figure outputs are regenerated in results/ and figures/.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.stats import binom

from src.beloved import (
    SharedMotifModel,
    collision_bound,
    complete_match_posterior,
    noisy_metrics,
    noisy_private_posterior,
    partial_pooling_posterior,
    sharp_collision_construction,
    wilson_interval,
)

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
SEEDS = [1729, 2718, 31415, 57721, 65537]
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.prop_cycle": matplotlib.cycler(color=COLORS),
        "mathtext.fontset": "dejavuserif",
    }
)


def write_csv(name, rows):
    path = RESULTS / name
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, basename):
    fig.savefig(
        FIGURES / f"{basename}.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(FIGURES / f"{basename}.png", bbox_inches="tight")
    plt.close(fig)


def baseline(trials):
    models = [
        ("Independent", SharedMotifModel(7, 4, 0, 0.32)),
        ("Shared motifs", SharedMotifModel(7, 4, 0.2, 0.15)),
    ]
    rows, seed_rows, pmf_rows = [], [], []
    for index, (label, model) in enumerate(models):
        all_counts = []
        for seed in SEEDS:
            # A distinct, fully recorded deterministic seed for each model.
            actual_seed = seed + index * 1_000_003
            counts = model.sample_false_counts(trials, actual_seed)
            all_counts.append(counts)
            seed_rows.append(
                {
                    "model": label,
                    "seed": actual_seed,
                    "trials": trials,
                    "count_any_false": int(np.sum(counts >= 1)),
                    "count_two_false": int(np.sum(counts >= 2)),
                    "total_false": int(counts.sum()),
                }
            )
        samples = np.concatenate(all_counts)
        row = {
            "model": label,
            "n_people": 7,
            "n_cues": 4,
            "common_rate": model.common_rate,
            "idio_rate": model.idio_rate,
            "marginal_match": model.marginal_match,
            "private_posterior": model.private_posterior,
            "expected_false": model.expected_false,
            "variance_false": model.variance_false,
            "pooled_entropy_bits": model.pooled_entropy(),
            "trials": int(len(samples)),
        }
        for name, minimum in [("any", 1), ("two", 2)]:
            count = int(np.sum(samples >= minimum))
            low, high = wilson_interval(count, len(samples))
            row.update(
                {
                    f"exact_{name}": model.tail(minimum),
                    f"mc_{name}": count / len(samples),
                    f"mc_{name}_count": count,
                    f"mc_{name}_ci_low": low,
                    f"mc_{name}_ci_high": high,
                }
            )
            p = model.tail(minimum)
            se = math.sqrt(p * (1 - p) / len(samples))
            if abs(count / len(samples) - p) > 6 * se + 1 / len(samples):
                raise AssertionError(f"Monte Carlo validation failed: {label} {name}")
        rows.append(row)
        for f, mass in enumerate(model.false_claim_pmf()):
            pmf_rows.append(
                {
                    "model": label,
                    "false_matchers": f,
                    "exact_probability": mass,
                    "mc_probability": np.mean(samples == f),
                }
            )
    write_csv("baseline.csv", rows)
    write_csv("baseline_seeds.csv", seed_rows)
    write_csv("baseline_pmf.csv", pmf_rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained")
    f = np.arange(7)
    width = 0.35
    for idx, (label, model) in enumerate(models):
        axes[0].bar(
            f + (idx - 0.5) * width,
            model.false_claim_pmf(),
            width,
            label=label,
            color=COLORS[idx],
        )
    axes[0].set(
        yscale="log",
        xlabel=r"False complete matchers $F$",
        ylabel="Probability",
        ylim=(1e-13, 2),
    )
    axes[0].set_xticks(f)
    axes[0].set_title("(a) Full distribution")
    axes[0].legend(frameon=False)
    x = np.arange(2)
    for idx, row in enumerate(rows):
        values = np.array([row["exact_any"], row["exact_two"]]) * 100
        axes[1].bar(
            x + (idx - 0.5) * width,
            values,
            width,
            label=row["model"],
            color=COLORS[idx],
        )
        mc = np.array([row["mc_any"], row["mc_two"]]) * 100
        lower = np.array([row["mc_any_ci_low"], row["mc_two_ci_low"]]) * 100
        upper = np.array([row["mc_any_ci_high"], row["mc_two_ci_high"]]) * 100
        axes[1].errorbar(
            x + (idx - 0.5) * width,
            mc,
            yerr=[mc - lower, upper - mc],
            fmt="k.",
            ms=3,
            capsize=2,
            lw=0.8,
        )
    axes[1].set_xticks(x, [r"$F\geq1$", r"$F\geq2$"])
    axes[1].set_ylabel("Probability (%)")
    axes[1].set_title("(b) Exact bars; simulation intervals")
    axes[1].set_ylim(0, 7.1)
    save_figure(fig, "fig01_baseline")
    return rows


def dependence_sweep():
    rows = []
    for c in np.linspace(0, 0.32, 161):
        model = SharedMotifModel.fixed_marginal(7, 4, 0.32, float(c))
        rows.append(
            {
                "common_rate": c,
                "idio_rate": model.idio_rate,
                "q": 0.32,
                "private_posterior": model.private_posterior,
                "mean_false": model.expected_false,
                "variance_false": model.variance_false,
                "prob_any_false": model.tail(1),
                "prob_two_false": model.tail(2),
                "pooled_entropy_bits": model.pooled_entropy(),
            }
        )
    write_csv("dependence_sweep.csv", rows)
    c = np.array([r["common_rate"] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.7), layout="constrained")
    for key, label in [
        ("prob_any_false", r"$\Pr(F\geq1)$"),
        ("prob_two_false", r"$\Pr(F\geq2)$"),
    ]:
        axes[0].plot(c, [100 * r[key] for r in rows], label=label, lw=1.6)
    axes[0].set(ylabel="Probability (%)", title="(a) Tail probabilities")
    axes[0].legend(frameon=False)
    axes[1].plot(
        c,
        [r["variance_false"] for r in rows],
        label=r"$\mathrm{Var}(F)$",
        color=COLORS[1],
    )
    axes[1].plot(
        c,
        [r["mean_false"] for r in rows],
        "--",
        label=r"$\mathrm{E}[F]$",
        color=COLORS[0],
    )
    axes[1].set(title="(b) Dispersion")
    axes[1].legend(frameon=False)
    axes[2].plot(c, [r["pooled_entropy_bits"] for r in rows], color=COLORS[2])
    axes[2].set(ylabel="Expected entropy (bits)", title="(c) After complete pooling")
    for ax in axes:
        ax.set_xlabel(r"Common cue probability $c$")
        ax.set_xlim(0, 0.32)
        ax.axvline(0.2, color=".65", lw=0.7, ls=":")
    save_figure(fig, "fig02_dependence")
    return rows


def crossover_and_asymptotics():
    q, c = 0.32, 0.2
    r = (q - c) / (1 - c)
    a0 = -math.log(q)
    b0 = -(1 - c) * math.log(r)
    rows = []
    for n in np.unique(np.round(np.geomspace(1, 10000, 101)).astype(int)):
        for k in range(1, 21):
            ind = SharedMotifModel(n + 1, k, 0, q)
            cor = SharedMotifModel(n + 1, k, c, r)
            rows.append(
                {
                    "n_rivals": int(n),
                    "n_people": int(n + 1),
                    "n_cues": k,
                    "expected_false": ind.expected_false,
                    "private_posterior": ind.private_posterior,
                    "independent_any": ind.tail(1),
                    "correlated_any": cor.tail(1),
                }
            )
    write_csv("finite_crossover.csv", rows)
    finite = []
    n = 10**8
    for k in range(1, 36):
        ind = SharedMotifModel(n + 1, k, 0, q)
        cor = SharedMotifModel(n + 1, k, c, r)
        finite.append(
            {
                "n_rivals": n,
                "n_cues": k,
                "independent_any": ind.tail(1),
                "correlated_any": cor.tail(1),
                "mean_false": ind.expected_false,
                "mean_threshold_k": math.log(n) / a0,
                "typical_threshold_k": math.log(n) / b0,
            }
        )
    write_csv("two_thresholds.csv", finite)
    path = []
    for target_mean in [0.05, 1.0]:
        for k in range(4, 301):
            # Here q=.32=8/25 and lambda is .05=1/20 or 1.  Construct the
            # integer floor exactly, rather than flooring an enormous float.
            rational_mean = Fraction(1, 20) if target_mean == 0.05 else Fraction(1, 1)
            population = rational_mean * Fraction(25, 8) ** k
            n = population.numerator // population.denominator
            ind = SharedMotifModel(n + 1, k, 0, q)
            cor = SharedMotifModel(n + 1, k, c, r)
            path.append(
                {
                    "target_mean": target_mean,
                    "n_cues": k,
                    "n_rivals": n,
                    "log10_n_rivals": math.log10(n),
                    "mean_false": ind.expected_false,
                    "private_posterior": ind.private_posterior,
                    "independent_any": ind.tail(1),
                    "correlated_any": cor.tail(1),
                }
            )
    write_csv("constant_mean_asymptotic.csv", path)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained")
    ks = np.array([d["n_cues"] for d in finite])
    axes[0].plot(
        ks, [d["independent_any"] for d in finite], label="Independent", lw=1.6
    )
    axes[0].plot(
        ks, [d["correlated_any"] for d in finite], label="Shared motifs", lw=1.6
    )
    axes[0].axvline(
        math.log(10**8) / a0, color=COLORS[0], lw=0.8, ls=":", label=r"$\log n/A$"
    )
    axes[0].axvline(
        math.log(10**8) / b0, color=COLORS[1], lw=0.8, ls=":", label=r"$\log n/B$"
    )
    axes[0].set(
        xlabel=r"Number of cues $k$",
        ylabel=r"$\Pr(F\geq1)$",
        xlim=(1, 30),
        ylim=(0, 1.03),
        title=r"(a) Finite population: $n=10^8$",
    )
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    high_confidence = [d for d in path if d["target_mean"] == 0.05]
    ks = np.array([d["n_cues"] for d in high_confidence])
    axes[1].plot(
        ks, [d["independent_any"] for d in high_confidence], label="Independent", lw=1.6
    )
    axes[1].plot(
        ks,
        [d["correlated_any"] for d in high_confidence],
        label="Shared motifs",
        lw=1.6,
    )
    axes[1].axhline(1 - math.exp(-0.05), color=".5", ls=":", lw=0.8)
    axes[1].set(
        xlabel=r"Number of cues $k$",
        ylabel=r"$\Pr(F\geq1)$",
        xlim=(4, 300),
        ylim=(0, 0.06),
        title=r"(b) Fixed mean: $n=\lfloor0.05q^{-k}\rfloor$",
    )
    axes[1].legend(frameon=False)
    save_figure(fig, "fig03_two_thresholds")
    # A supplementary finite size landscape, with no asymptotic terminology.
    ns = np.unique(np.round(np.geomspace(1, 10000, 101)).astype(int))
    data = np.array(
        [
            [SharedMotifModel(int(n) + 1, k, 0, q).tail(1) for n in ns]
            for k in range(1, 21)
        ]
    )
    fig, ax = plt.subplots(figsize=(5.8, 3.0), layout="constrained")
    mesh = ax.pcolormesh(
        np.log10(ns),
        np.arange(1, 21),
        data,
        shading="nearest",
        cmap="cividis",
        vmin=0,
        vmax=1,
        rasterized=True,
    )
    xx = np.linspace(0, 4, 300)
    ax.plot(xx, np.log(10) * xx / a0, color="white", ls="--", lw=1.2)
    ax.set(
        xlabel=r"$\log_{10} n$ (number of rivals)",
        ylabel=r"Number of cues $k$",
        ylim=(1, 20),
    )
    fig.colorbar(mesh, ax=ax, label=r"Independent $\Pr(F\geq1)$")
    save_figure(fig, "figS01_finite_crossover")
    return {
        "q": q,
        "c": c,
        "r": r,
        "a0": a0,
        "b0": b0,
        "mean_kappa": 1 / a0,
        "typical_kappa": 1 / b0,
        "constant_mean1_k60": next(
            d for d in path if d["target_mean"] == 1 and d["n_cues"] == 60
        ),
        "constant_mean1_k300": next(
            d for d in path if d["target_mean"] == 1 and d["n_cues"] == 300
        ),
        "constant_mean005_k60": next(
            d for d in path if d["target_mean"] == 0.05 and d["n_cues"] == 60
        ),
        "constant_mean005_k300": next(
            d for d in path if d["target_mean"] == 0.05 and d["n_cues"] == 300
        ),
    }


def noise_robustness():
    rows = []
    for a in [0.65, 0.8, 0.95, 1.0]:
        for tau in [0.9, 0.95]:
            for k in range(1, 41):
                rows.append(noisy_metrics(7, k, a, 0.32, tau))
    write_csv("noise_robustness.csv", rows)
    calibration = []
    for a, k in [(0.8, 8), (0.8, 20), (1.0, 4)]:
        h = np.arange(k + 1)
        b = noisy_private_posterior(7, k, a, 0.32, h)
        for count, post in zip(h, b):
            target = float(binom.pmf(count, k, a))
            rival = float(binom.pmf(count, k, 0.32))
            mass = (target + 6 * rival) / 7
            if mass > 0:
                calibration.append(
                    {
                        "target_match": a,
                        "n_cues": k,
                        "n_matches": int(count),
                        "posterior": post,
                        "focal_observation_probability": mass,
                        "joint_true_and_observation": target / 7,
                        "calibration_residual": post * mass - target / 7,
                    }
                )
    write_csv("calibration.csv", calibration)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained")
    for idx, a in enumerate([0.65, 0.8, 0.95, 1.0]):
        selected = [
            d for d in rows if d["target_match"] == a and d["threshold"] == 0.95
        ]
        ks = [d["n_cues"] for d in selected]
        axes[0].plot(
            ks,
            [d["true_claim_probability"] for d in selected],
            label=f"s = {a:g}",
            color=COLORS[idx],
            lw=1.5,
        )
        axes[1].plot(
            ks,
            [d["expected_false_claims"] for d in selected],
            color=COLORS[idx],
            lw=1.5,
        )
    axes[0].set(
        xlabel=r"Number of cues $k$",
        ylabel="True recipient claim probability",
        ylim=(-0.02, 1.04),
        title="(a) Recognition under noisy matching",
    )
    axes[0].legend(frameon=False, ncol=2)
    axes[1].axhline(0.05 / 0.95, color=".35", ls="--", lw=0.8, label=r"$(1-\tau)/\tau$")
    axes[1].set(
        xlabel=r"Number of cues $k$",
        ylabel="Expected false claims",
        ylim=(0, 0.06),
        title=r"(b) Calibrated claims at $\tau=0.95$",
    )
    axes[1].legend(frameon=False)
    save_figure(fig, "fig04_noisy_recognition")
    return [d for d in rows if d["n_cues"] in [4, 8, 12, 20] and d["threshold"] == 0.95]


def bound_and_pooling():
    rows = []
    for tau in np.linspace(0.5, 0.99, 100):
        for m in [1, 2, 6]:
            sharp = sharp_collision_construction(float(tau), m)
            rows.append(
                {
                    "threshold": tau,
                    "minimum_false": m,
                    "upper_bound": collision_bound(tau, m),
                    **sharp,
                }
            )
    write_csv("sharp_collision_bound.csv", rows)
    pooling = []
    for h in range(1, 8):
        for ell in range(8 - h):
            pooling.append(
                {
                    "disclosed_matchers": h,
                    "disclosed_nonmatchers": ell,
                    "unobserved_candidates": 7 - h - ell,
                    "posterior_each_matcher": partial_pooling_posterior(
                        7, 4, 0.32, h, ell
                    ),
                }
            )
    write_csv("partial_pooling.csv", pooling)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained")
    for idx, m in enumerate([1, 2, 6]):
        selected = [d for d in rows if d["minimum_false"] == m]
        axes[0].plot(
            [d["threshold"] for d in selected],
            [d["upper_bound"] for d in selected],
            label=f"m = {m}",
            color=COLORS[idx],
        )
    axes[0].set(
        xlabel=r"Claim threshold $\tau$",
        ylabel=r"Upper bound on $\Pr(F_\tau\geq m)$",
        title="(a) A sharp confidence budget",
        xlim=(0.5, 1),
        ylim=(0, 1.03),
    )
    axes[0].legend(frameon=False)
    hs = np.arange(1, 8)
    axes[1].plot(
        hs,
        [partial_pooling_posterior(7, 4, 0.32, int(h), 0) for h in hs],
        "o-",
        ms=3,
        label="Other rows unobserved",
    )
    axes[1].plot(
        hs, 1 / hs, "s--", ms=3, label="All other rows ruled out", color=COLORS[1]
    )
    axes[1].set(
        xlabel=r"Disclosed complete matchers $h$",
        ylabel="Posterior per matching candidate",
        title="(b) Disclosure changes the evidence",
        xticks=hs,
        ylim=(0, 1.04),
    )
    axes[1].legend(frameon=False, fontsize=7)
    save_figure(fig, "fig05_bound_and_pooling")
    return {
        "tau95_m1": collision_bound(0.95, 1),
        "tau95_m2": collision_bound(0.95, 2),
        "partial_two": partial_pooling_posterior(7, 4, 0.32, 2, 0),
        "complete_two": 0.5,
    }


def validate_outputs(summary):
    """Record substantive test results and exact probability interval coverage."""
    transcript = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(stream=transcript, verbosity=2).run(suite)
    (RESULTS / "test_stdout.txt").write_text(transcript.getvalue(), encoding="utf-8")
    coverage = []
    for row in summary["baseline"]:
        for name in ["any", "two"]:
            low, high = row[f"mc_{name}_ci_low"], row[f"mc_{name}_ci_high"]
            exact = row[f"exact_{name}"]
            coverage.append(
                {
                    "model": row["model"],
                    "event": f"at_least_{1 if name=='any' else 2}_false",
                    "exact_probability": exact,
                    "mc_probability": row[f"mc_{name}"],
                    "wilson_level": 0.95,
                    "ci_low": low,
                    "ci_high": high,
                    "exact_in_interval": bool(low <= exact <= high),
                }
            )
    audit = {
        "test_count": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "successful": result.wasSuccessful(),
        "test_runner": "unittest.TextTestRunner",
        "interval_comparisons": coverage,
        "all_exact_probabilities_in_95pct_wilson_intervals": all(
            d["exact_in_interval"] for d in coverage
        ),
        "monte_carlo_episodes_total": sum(d["trials"] for d in summary["baseline"]),
        "asymptotic_population_rule": "floor(lambda * (25/8)**k), using exact Fraction arithmetic",
    }
    (RESULTS / "verification.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    if not result.wasSuccessful():
        raise AssertionError(
            "Substantive model checks failed; see results/test_stdout.txt"
        )
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials-per-seed", type=int, default=100_000)
    args = parser.parse_args()
    if args.trials_per_seed < 1000:
        parser.error("--trials-per-seed must be at least 1000")
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    baseline_rows = baseline(args.trials_per_seed)
    dependence_sweep()
    asymptotics = crossover_and_asymptotics()
    noise = noise_robustness()
    bounds = bound_and_pooling()
    summary = {
        "data_type": "Synthetic exact probabilities and cue level Monte Carlo; no human data",
        "baseline": baseline_rows,
        "multiple_claim_amplification": baseline_rows[1]["exact_two"]
        / baseline_rows[0]["exact_two"],
        "asymptotics": asymptotics,
        "noisy_selected_results": noise,
        "bounds_and_pooling": bounds,
    }
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    verification = validate_outputs(summary)
    manifest = {
        "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "rng": "numpy.random.Generator(PCG64)",
        "base_seeds": SEEDS,
        "second_model_seed_offset": 1_000_003,
        "trials_per_seed": args.trials_per_seed,
        "cue_simulation_batch_size": 20_000,
        "test_count": verification["test_count"],
        "tests_successful": verification["successful"],
        "source_sha256": {},
    }
    for path in [
        ROOT / "src/beloved.py",
        ROOT / "scripts/run_experiments.py",
        ROOT / "tests/test_models.py",
    ]:
        manifest["source_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    (RESULTS / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(ROOT),
                "baseline": baseline_rows,
                "amplification": summary["multiple_claim_amplification"],
                "asymptotics": asymptotics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
