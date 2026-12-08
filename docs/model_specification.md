# Model specification and numerical dictionary

## Object of inference

The hidden variable `Z` is the one intended autobiographical source among `N` candidates. Attribution to this source is the inference target. The main channels assume `N >= 2`, `k >= 1`, and uniform candidate priors; the general confidence theorem allows a nonuniform prior.

All readers' probabilities are conditional probabilities under one joint generative law. Calibration is defined relative to that common law, including its prior over identities.

## Who knows what

| Observer | Observations | Knows channel parameters? |
| --- | --- | --- |
| Private reader `i` | Public cue labels and their own match vector `M[i,:]` | Yes |
| Partially informed observer | A predetermined set of disclosed rows | Yes |
| Fully pooled observer | Entire match matrix | Yes |
| Bare public observer | Cue labels with no relationship histories | Yes |

Public labels have no direct identity information by assumption. In the correlated channel, `C[j]`, the indicator that cue `j` is common to all candidates, is hidden. If that indicator is disclosed, use the conditional posterior given `C`, not the earlier marginal posterior.

## Parameters

| Symbol | Meaning | Baseline |
| --- | --- | --- |
| `N` | Candidates, including the one true source | 7 |
| `n=N-1` | Rival candidates | 6 |
| `k` | Number of independent modelled cue dimensions | 4 |
| `q` | A rival's marginal probability of matching one cue | 0.32 |
| `c` | Probability a cue is common to every candidate | 0 or 0.20 |
| `r` | Rival match probability conditional on a noncommon cue | 0.32 or 0.15 |
| `s` | True source cue recognition probability in the noisy channel | 0.65, 0.80, 0.95, 1 |
| `tau` | Minimum private posterior for a claim | 0.90 or 0.95 in sweeps |

The correlated matched marginal comparison holds `q=c+(1-c)*r` constant. For fixed `q<1`, `0<=c<=q` and `r=(q-c)/(1-c)`.

## Hard recognition channel

1. Draw `Z` uniformly.
2. Set every entry of the target row to one.
3. For each cue, draw its latent commonness independently.
4. A common cue matches every reader. For a noncommon cue, draw each rival's match independently with probability `r`.
5. Give reader `i` only their own row.

Every rival individually matches a cue with probability `q`, and matches all cues with probability `q**k`. A complete matcher has posterior `b=1/(1+n*q**k)`; any mismatch gives posterior zero. Conditional on `G`, the number of common cues, the rival count is binomial with success probability `r**(k-G)`. The main exact calculation averages over `G~Binomial(k,c)`.

This is a planted, publication conditioned cue channel. A policy that selects cues after inspecting complete relationships would enter the generative likelihood as an additional mechanism.

## Counts and information

| Quantity | Definition | Important distinction |
| --- | --- | --- |
| `F` | Number of rival rows matching every cue | Not automatically a high confidence count |
| `F_tau` | Number of incorrect readers with posterior at least `tau` | In the hard model equals `F` only when `b>=tau` |
| `T_tau` | Indicator that the true reader claims | Either zero or one |
| `H_pool` | Expected entropy after all rows are disclosed | Computed in bits as `E log2(1+F)` |
| `P_any` | Probability `F>=1` | A probability across generated episodes |
| `P_two` | Probability `F>=2` | Not monotone in commonness in general |

Natural logarithms appear in likelihood ratios and asymptotic exponents. Entropies stored in the result tables are explicitly in bits. Simulation intervals quantify Monte Carlo uncertainty under the specified channels.

## Noisy channel

Here target entries are independent Bernoulli(`s`), rival entries independent Bernoulli(`q`), conditional on `Z`. This channel does not contain the correlated shared motif mechanism. Each reader uses the target-to-rival likelihood ratio of their entire match pattern. The pooled observer compares complete candidate likelihoods. A valid posterior cannot be obtained by simply normalising the private posteriors.

For interior `s>q`, the pooled uniform prior posterior is proportional to `exp(beta*h_i)`, with `beta=log(s*(1-q)/(q*(1-s)))`. The entropy derivative is a statement for a fixed observed score vector. It is not automatically a statement about how average entropy varies when the data generating process changes.

## What is fixed and what varies

- Baseline comparison: `N,k,q` fixed; cross reader dependence changes.
- Commonness sweep: `c` changes and `r` compensates to keep `q` fixed.
- Finite specificity surface: `N,k` vary under independence.
- Mean critical scaling: `n=floor(lambda*q**(-k))`, with exact rational arithmetic for the chosen `q` and `lambda`; `k` grows. This sequence separates mean and typical asymptotic behaviour.
- Recognition sweep: `s,k,tau` vary; `N=7,q=.32` fixed under conditional independence.
- Pooling comparison: disclosure changes; the likelihood includes exactly which fixed rows are observed.

## Boundaries and failure modes

The software handles `k=0`, `N=1`, and endpoint probabilities to verify implementation limits, although the manuscript's main nondegenerate channel excludes these cases. Multiple hard complete matches are impossible when `q=0` and `k>0`; an allmismatch target observation is impossible under perfect recognition. An impossible observation has an undefined posterior and is handled explicitly by the implementation.

The calibration bound can appear violated if readers use the wrong prior, underestimate how often other readers share a motif, treat paraphrases as independent cues, ignore informative sample selection, or continue to use a private likelihood after additional information is disclosed. Such a violation diagnoses a changed inference problem; it does not refute the stated theorem.


## Dependence, disclosure, and parameter uncertainty

The partial disclosure formula in main text Equation (7) uses the independent rival channel (c = 0). Cue columns are independent conditional on the intended source in both the independent and shared motif channels; shared motifs introduce dependence **between readers within a column**. The shared motif partial pooling likelihood in Supplementary Equation (S8) is separate and is not plotted in Figure S1(b). Given only the number G of common cues, the complete match indicators are independent, whereas full match rows need not be. Full rival rows are independent conditional on the intended source and the entire commonness vector.

Known channel parameters are used for the explicit numerical calculations. A hierarchical model can instead integrate uncertain parameters. The general confidence bound remains valid under that joint model for correctly marginalised posteriors; this does not automatically give a guarantee conditional on every fixed parameter value.
