# On the Non-Uniqueness of the Beloved

Computational reproducibility code accompanying the article by Aryan Gupta (independent researcher). The implementation studies private recognition, pooled identification, shared motifs and noisy cue recognition. All data are generated from mathematical models; no human participants, private histories, external datasets or online services are used.

## Quick start

Use Python 3.12 or 3.13 (the original numerical run used 3.12.14; this release was verified with 3.13.5). From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead. The default run regenerates eleven CSV tables, summary and verification JSON, six figure pairs (PDF and PNG), and runs all 18 unit tests. It performs five seeded simulations of 100,000 episodes for each of two channels (one million episodes total). No LaTeX installation is required.

To run only the tests:

```sh
python -m unittest discover -s tests -v
```

The runner overwrites numerical outputs in `results/` and creates `figures/`. Keep the downloaded release or a clean Git checkout to compare against the frozen reference results. A quick exploratory run can use `python scripts/reproduce.py --trials-per-seed 1000`, but its simulation outputs will not reproduce the paper's Monte Carlo results.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/beloved.py` | Exact models, likelihoods, moments, entropy and simulations |
| `scripts/run_experiments.py` | Numerical and figure generation pipeline |
| `scripts/reproduce.py` | Entry point for complete reproduction |
| `tests/test_models.py` | Model, calibration, likelihood, pooling, endpoint and sampler checks |
| `docs/model_specification.md` | Model assumptions, parameters and numerical dictionary |
| `docs/verification.md` | Computational provenance and release verification |
| `results/` | Frozen numerical outputs, seeds, run metadata and test records |
| `requirements.txt` | Pinned direct numerical dependencies |
| `CITATION.cff` | Citation metadata for the software |
| `SHA256SUMS.txt` | Integrity hashes for this release |

## Mapping outputs to the article

| Article item | Generated figure basename or numerical file |
| --- | --- |
| Table 1 | `results/baseline.csv` |
| Figure 1 | `figures/fig01_baseline` |
| Figure 2 | `figures/fig02_dependence` |
| Figure 3 | `figures/fig03_two_thresholds` |
| Figure S1 | `figures/fig05_bound_and_pooling` |
| Figure S2 | `figures/fig04_noisy_recognition` |
| Figure S3 | `figures/figS01_finite_crossover` |

Each figure is generated in both PDF and PNG formats. Additional CSV tables record exact distributions, seed level simulation counts, dependence sweeps, asymptotic sequences, disclosure, recognition noise and calibration. `results/summary.json` contains headline numerical values. See the model specification for notation and interpretation. In particular, `F` counts rival complete matches and is not automatically the number of false high confidence claims `F_tau`.

## Verification and citation

The shipped numerical outputs can be compared with a new run. Direct numerical package versions and random seeds are recorded in `results/run_manifest.json`; differences in platform metadata, timestamps, test timings and figure rendering are expected. See `docs/verification.md` for this release's checks.

On systems with GNU coreutils, verify the downloaded release before running it with:

```sh
sha256sum -c SHA256SUMS.txt
```

Cite the software using the metadata in `CITATION.cff` and the archived release DOI if one has been assigned. The repository contains computational material only, not the manuscript or supplementary proofs.

The implementation and documentation were developed with ChatGPT assistance under the author's direction. The accompanying article discloses this assistance.
