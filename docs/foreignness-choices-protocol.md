# Foreignness-choice benchmark: protocol

Fixed protocol for comparing, selecting, and testing candidate foreignness definitions **before evaluating against T-cell outcomes** on development cohorts (commit hash and timestamp serve as registration; post-hoc updates are logged under [Deviations](#deviations)). Addresses [weirdo #8](https://github.com/pirl-unc/weirdo/issues/8) following the [viral T-cell benchmark](viral-tcell-benchmark.md): does any foreignness definition add T-cell recognition signal beyond MHC presentation on independent data?

## Status

Updated after the third generation. **Nothing has been confirmed on sealed data, for foreignness or for composition.**

| Hypothesis | Development result | Sealed result |
| --- | --- | --- |
| Any of 26 foreignness definitions, viral | none passes the gate (best z +1.68) | not opened |
| `nn_full_whole`, neoepitope | OR 1.21 per SD, z +2.70 | first holdout 0.90 (0.67-1.19); second set 1.09 (0.85-1.40); pooled 1.00 (0.83-1.21) |
| Whole-peptide "novelty" (two or more mismatches), neoepitope | explained by cohort mix; OR 1.11, fails the gate | not opened |
| TCR-face aromatic share, viral | OR 1.26 (1.16-1.38), z +5.5 | 1.01 (0.82-1.24), effectively vaccinia only |
| TCR-face aromatic share, neoepitope | OR 1.24 (1.09-1.40), z +3.3 | 0.99 (0.83-1.19) |

Predicted MHC presentation remains the only reliable predictor in these data; further candidates require new sealed cohorts.

## Domains

| Domain | Peptides | Why |
| --- | --- | --- |
| `viral` | Pathogen-derived peptides | Where most T-cell data with tested negatives exist |
| `neoepitope` | Peptides carrying tumour mutations | Where nearest-self distance has real dynamic range, and what the issue requires before WEIRDO can affect vaccine ranking |

Domains are analyzed and decided independently.

## Data

Sources: IEDB class-I human T-cell assay exports (exact HLA allele, 8–14mers, positive/negative outcome) plus the HLA Ligand Atlas (CC-BY 4.0; Marcu et al., JITC 2021) for presented-self references. Cohorts (`scripts/foreignness_cohorts.py`) were selected from publication counts and titles before any scoring.

- Direct ex-vivo and short-term restimulated rows only (engineered TCR lines/clones and pMHC binding-only assays excluded).
- Within a cohort/exposure stratum, a peptide-HLA pair is **Positive if any assay is positive and Negative only if all are negative** (IEDB epitope rule; updated before scoring from an earlier draft that dropped mixed pairs, which had retained only 19/67 and 1/31 positives in two neoantigen cohorts).
- Inclusion thresholds: ≥5 positives and ≥5 negatives for pooled models; ≥15 of each for standalone cohort reporting.

### Development and holdout

`assign_role` keeps four prior viral cohorts in development, holds out vaccinia Dryvax (largest binder-matched viral screen) and TESLA (PMID 33038342, standard neoepitope benchmark) by design, and holds out 25% of remaining cohorts via salted SHA-256 hash. Development never reads holdout rows; holdout rows sharing any 7-mer with same-domain development peptides are dropped before scoring.

- **Vaccinia Dryvax** (IEDB 1000279/1000276): ~21,400 pairs (137 positive), single virus; predicted-binder ELISPOT library with pool-inferred negatives and "Not determined" restriction (HLA = nominating allele).
- **Neoepitope holdout:** TESLA + one hashed cohort (64 positive / 1,688 pairs); underpowered for modest effects.

Approximate holdout power (one-sided α = 0.025, unit-variance score, 0–25% covariate information loss):

| True odds ratio per SD | Neoepitope holdout | Vaccinia holdout |
| ---: | ---: | ---: |
| 1.10 | 9-11% | 16-20% |
| 1.20 | 24-30% | 45-57% |
| 1.30 | 43-54% | 76-86% |
| 1.50 | 79-89% | 98-100% |

Only large effects can be reliably confirmed here; failed tests are reported with the effect sizes they can/cannot exclude.

## Candidates

Registered candidates (per peptide, or per peptide-allele where allele-conditioned; `nn_prereg` is incumbent):

| Id | Family | Definition |
| --- | --- | --- |
| `nn_prereg` | incumbent | Nearest-human BLOSUM62 distance on the TCR face, one sampled window per protein |
| `nn_full` | reference | Exact nearest distance to every human window (TCR face, BLOSUM62) |
| `soft_full` | reference | Soft maximum, beta = 1, over every human window |
| `nn_full_whole` | reference | As `nn_full` over the whole peptide, anchors included |
| `nn_allele_motif` | presentation-conditioned | Exact nearest distance among human windows whose P2/P-omega pair is compatible with the query allele |
| `soft_allele_motif` | presentation-conditioned | Soft maximum over the same allele-compatible windows |
| `nn_atlas_all` | presented self | Nearest distance to HLA Ligand Atlas class-I ligands of the same length |
| `nn_atlas_allele` | presented self | Nearest distance to Atlas ligands predicted to bind the query allele (pooled fallback below 200) |
| `soft_atlas_allele` | presented self | Soft maximum over the same set |
| `nn_full_blosum50` | matrix | `nn_full` with BLOSUM50 |
| `nn_full_pmbec` | matrix | `nn_full` with the PMBEC matrix |
| `nn_full_physchem` | matrix | `nn_full` in a space of hydropathy, volume and polarity from the package tables |
| `nn_full_hamming` | matrix | Fraction of mismatched face positions to the nearest window |
| `kmer_absent_4`, `kmer_absent_5`, `kmer_absent_6` | rarity | Fraction of face k-mers absent from the human proteome |
| `surprisal_3`, `surprisal_4`, `surprisal_5` | rarity | Mean smoothed surprisal of face k-mers under the human proteome |
| `cond_logistic`, `cond_mlp_small`, `cond_mlp_large`, `cond_trees` | learned, presentation-matched | Probability that a binder is non-self, trained on human versus non-viral, non-human peptides **matched on predicted presentation**; no virus is ever in training |
| `mismatch_whole`, `mismatch_face` | mutation comparators | Mismatches to the nearest human window, whole peptide or face |
| `dai` | mutation comparator | Differential agretopicity: predicted affinity of the nearest human window over the peptide's |

Composition covariates (not candidates): TCR-face hydropathy and TCR-face aromatic fraction. Later additions are logged in [Deviations](#deviations) as exploratory; holdout is never used for selection.

## Estimand

Logistic regression coefficient of within-stratum standardized score `s`, adjusted for: stratum (cohort × exposure) fixed effects, restricted cubic spline of logit MHCflurry presentation score, allele and (viral) source-species fixed effects (levels <15 rows pooled), peptide length, log assay count, log subjects tested, and both composition baselines. Standard errors cluster on 7-mer overlap clusters merged with same-cohort source-protein groups. Per-cohort fits provide sign consistency and DerSimonian-Laird random-effects (`RE OR`) summaries.

## Selection

Per domain, among candidates with ≥90% development coverage:

1. positive pooled coefficient and positive in ≥60% of standalone-reported cohorts;
2. pooled z ≥ 1.645;
3. highest z wins (ties broken by simpler family in table order).

If none qualifies, **no candidate advances and the holdout stays sealed**. Development Bonferroni-adjusted p-values are reported alongside raw p; development estimates are optimistic by selection.

## Holdout test

Each domain's selected candidate is committed to [Deviations](#deviations) and `scripts/benchmark_foreignness_choices.py` **before** running the holdout once under the identical model. **Confirmed** requires one-sided cluster-robust z > 1.96 (α = 0.025 per domain) **and** OR ≥ 1.10 per SD. A confirmed neoepitope result is the minimum prerequisite before WEIRDO may influence default neoepitope ranking (viral-only results do not suffice).

## Development results

Run 2026-10-15 after commit `b58da11` on 44 development cohorts: 31 viral (5,476 assays, 1,622 positive) and 13 neoepitope (2,583 assays, 486 positive); 3,773 7-mer clusters merging to 1,751 protein-joined clusters. Presentation-matched classifiers trained on 56,142 peptides (validation AUC 0.625–0.638); Atlas holds 90,425 class-I ligands across 51 alleles; anchor motifs match expected specificity (e.g. HLA-A\*02:01: L/M at P2, V/L/I at P-omega).

Tables report adjusted OR per within-cohort SD ([Estimand](#estimand)), share of standalone cohorts with positive coefficient (`Cohorts +`), DerSimonian-Laird `RE OR`, and one-sided p (Bonferroni ×26).

### Viral: no candidate advances

| Candidate | Family | Coverage | OR/SD (95% CI) | z | p (Bonf.) | Cohorts + | RE OR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cond_trees` | learned, presentation-matched | 1.00 | 1.06 (0.99-1.13) | +1.68 | 0.047 (1.00) | 50% (18) | 0.94 |
| `nn_prereg` | incumbent | 1.00 | 1.07 (0.97-1.18) | +1.40 | 0.081 (1.00) | 61% (18) | 1.07 |
| `cond_logistic` | learned, presentation-matched | 1.00 | 1.05 (0.98-1.12) | +1.39 | 0.083 (1.00) | 39% (18) | 0.92 |
| `cond_mlp_small` | learned, presentation-matched | 1.00 | 1.05 (0.98-1.12) | +1.31 | 0.095 (1.00) | 39% (18) | 0.95 |
| `soft_allele_motif` | presentation-conditioned | 1.00 | 1.08 (0.96-1.21) | +1.31 | 0.096 (1.00) | 67% (18) | 1.14 |
| `nn_allele_motif` | presentation-conditioned | 1.00 | 1.06 (0.96-1.17) | +1.19 | 0.118 (1.00) | 67% (18) | 1.13 |
| `kmer_absent_5` | rarity | 1.00 | 1.04 (0.96-1.11) | +0.96 | 0.169 (1.00) | 44% (18) | 1.27 |
| `nn_full_whole` | reference | 1.00 | 1.04 (0.95-1.14) | +0.89 | 0.187 (1.00) | 78% (18) | 1.17 |
| `kmer_absent_4` | rarity | 1.00 | 1.01 (0.98-1.05) | +0.75 | 0.225 (1.00) | 100% (6) | 1.94 |
| `surprisal_4` | rarity | 1.00 | 1.03 (0.95-1.12) | +0.74 | 0.231 (1.00) | 50% (18) | 0.99 |
| `cond_mlp_large` | learned, presentation-matched | 1.00 | 1.03 (0.96-1.10) | +0.73 | 0.233 (1.00) | 56% (18) | 0.96 |
| `surprisal_3` | rarity | 1.00 | 1.03 (0.94-1.13) | +0.70 | 0.243 (1.00) | 50% (18) | 0.99 |
| `mismatch_whole` | mutation comparator | 1.00 | 1.03 (0.90-1.19) | +0.45 | 0.325 (1.00) | 67% (18) | 1.07 |
| `dai` | mutation comparator | 1.00 | 1.01 (0.94-1.09) | +0.31 | 0.377 (1.00) | 44% (18) | 0.96 |
| `surprisal_5` | rarity | 1.00 | 1.01 (0.92-1.12) | +0.29 | 0.385 (1.00) | 44% (18) | 1.02 |
| `soft_full` | reference | 1.00 | 1.01 (0.85-1.20) | +0.09 | 0.463 (1.00) | 56% (18) | 1.08 |
| `nn_atlas_all` | presented self | 0.90 | 1.00 (0.93-1.07) | -0.08 | 0.533 (1.00) | 44% (16) | 1.00 |
| `nn_full_pmbec` | matrix | 1.00 | 0.99 (0.90-1.08) | -0.23 | 0.592 (1.00) | 56% (18) | 1.14 |
| `nn_full` | reference | 1.00 | 0.98 (0.85-1.14) | -0.24 | 0.594 (1.00) | 56% (18) | 1.10 |
| `nn_full_physchem` | matrix | 1.00 | 0.98 (0.84-1.14) | -0.26 | 0.602 (1.00) | 72% (18) | 1.12 |
| `nn_full_blosum50` | matrix | 1.00 | 0.98 (0.84-1.14) | -0.28 | 0.612 (1.00) | 61% (18) | 1.12 |
| `soft_atlas_allele` | presented self | 0.90 | 0.97 (0.89-1.07) | -0.59 | 0.723 (1.00) | 50% (16) | 1.03 |
| `nn_atlas_allele` | presented self | 0.90 | 0.97 (0.88-1.07) | -0.60 | 0.727 (1.00) | 44% (16) | 1.04 |
| `mismatch_face` | mutation comparator | 1.00 | 0.98 (0.90-1.05) | -0.64 | 0.739 (1.00) | 61% (18) | 1.10 |
| `nn_full_hamming` | matrix | 1.00 | 0.97 (0.91-1.04) | -0.85 | 0.802 (1.00) | 67% (18) | 1.08 |
| `kmer_absent_6` | rarity | 0.97 | 0.95 (0.88-1.02) | -1.50 | 0.933 (1.00) | 56% (18) | 1.06 |

No candidate passes: `cond_trees` reaches z = +1.68 with only 50% cohort consistency (incumbent `nn_prereg`: +1.40; heterogeneity I² ≈ 0.85). **Viral holdout remains sealed.**

### Neoepitope: one selection

| Candidate | Family | Coverage | OR/SD (95% CI) | z | p (Bonf.) | Cohorts + | RE OR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nn_full_whole` | reference | 1.00 | 1.21 (1.05-1.40) | +2.70 | 0.003 (0.09) | 100% (7) | 1.29 |
| `mismatch_face` | mutation comparator | 1.00 | 1.21 (1.04-1.40) | +2.54 | 0.005 (0.14) | 57% (7) | 1.15 |
| `nn_full_hamming` | matrix | 1.00 | 1.20 (1.04-1.38) | +2.49 | 0.006 (0.17) | 57% (7) | 1.15 |
| `nn_full_physchem` | matrix | 1.00 | 1.20 (1.03-1.40) | +2.35 | 0.009 (0.24) | 57% (7) | 1.16 |
| `nn_full_pmbec` | matrix | 1.00 | 1.20 (1.03-1.39) | +2.30 | 0.011 (0.28) | 86% (7) | 1.30 |
| `kmer_absent_6` | rarity | 0.97 | 1.20 (1.02-1.41) | +2.25 | 0.012 (0.32) | 67% (6) | 1.36 |
| `kmer_absent_5` | rarity | 1.00 | 1.13 (1.00-1.27) | +1.91 | 0.028 (0.73) | 20% (5) | 0.94 |
| `nn_full` | reference | 1.00 | 1.15 (0.99-1.34) | +1.88 | 0.030 (0.77) | 57% (7) | 1.17 |
| `soft_full` | reference | 1.00 | 1.18 (0.99-1.40) | +1.84 | 0.033 (0.85) | 86% (7) | 1.29 |
| `nn_full_blosum50` | matrix | 1.00 | 1.15 (0.99-1.33) | +1.81 | 0.035 (0.91) | 71% (7) | 1.16 |
| `surprisal_3` | rarity | 1.00 | 1.15 (0.99-1.33) | +1.80 | 0.036 (0.93) | 57% (7) | 1.13 |
| `mismatch_whole` | mutation comparator | 1.00 | 1.11 (0.98-1.27) | +1.65 | 0.050 (1.00) | 83% (6) | 1.07 |
| `surprisal_4` | rarity | 1.00 | 1.12 (0.97-1.30) | +1.52 | 0.064 (1.00) | 57% (7) | 1.12 |
| `nn_allele_motif` | presentation-conditioned | 1.00 | 1.12 (0.94-1.34) | +1.28 | 0.100 (1.00) | 86% (7) | 1.24 |
| `soft_allele_motif` | presentation-conditioned | 1.00 | 1.12 (0.93-1.35) | +1.21 | 0.112 (1.00) | 86% (7) | 1.24 |
| `surprisal_5` | rarity | 1.00 | 1.08 (0.94-1.25) | +1.06 | 0.145 (1.00) | 57% (7) | 1.05 |
| `nn_prereg` | incumbent | 1.00 | 1.05 (0.88-1.24) | +0.53 | 0.297 (1.00) | 71% (7) | 1.10 |
| `cond_mlp_large` | learned, presentation-matched | 1.00 | 1.03 (0.91-1.18) | +0.50 | 0.307 (1.00) | 43% (7) | 1.05 |
| `cond_logistic` | learned, presentation-matched | 1.00 | 1.03 (0.90-1.19) | +0.42 | 0.338 (1.00) | 29% (7) | 0.86 |
| `cond_trees` | learned, presentation-matched | 1.00 | 1.04 (0.88-1.22) | +0.42 | 0.339 (1.00) | 29% (7) | 0.88 |
| `nn_atlas_all` | presented self | 1.00 | 1.02 (0.87-1.20) | +0.28 | 0.390 (1.00) | 86% (7) | 1.28 |
| `cond_mlp_small` | learned, presentation-matched | 1.00 | 1.01 (0.89-1.16) | +0.19 | 0.426 (1.00) | 43% (7) | 0.88 |
| `soft_atlas_allele` | presented self | 1.00 | 1.00 (0.84-1.21) | +0.05 | 0.479 (1.00) | 71% (7) | 1.31 |
| `nn_atlas_allele` | presented self | 1.00 | 1.00 (0.84-1.20) | +0.03 | 0.490 (1.00) | 71% (7) | 1.29 |
| `dai` | mutation comparator | 1.00 | 0.96 (0.81-1.12) | -0.55 | 0.710 (1.00) | 57% (7) | 0.95 |
| `kmer_absent_4` | rarity | 1.00 | 0.94 (0.81-1.09) | -0.84 | 0.799 (1.00) | 100% (1) | - |

`nn_full_whole` is selected (OR 1.21, 95% CI 1.05–1.40, z = +2.70, Bonf. p = 0.09, 7/7 cohorts positive, RE OR 1.29, I² = 0). `mismatch_face` and `nn_full_hamming` fail the 60% sign gate (57%); `nn_prereg`, Atlas, learned classifiers, and `dai` are null.

### What the selected score is separating (exploratory, after selection)

**Correction:** an earlier revision misread the raw table below as evidence that ≥2-mismatch peptides drove the signal. Raw positive rates across the 13 neoepitope development cohorts:

| Mismatches | 0 (self-identical) | 1 | 2 | 3 | 4 or more |
| --- | ---: | ---: | ---: | ---: | ---: |
| Peptides | 119 | 2,112 | 163 | 147 | 42 |
| Positive rate | 14% | 16% | 37% | 35% | 38% |

Crude OR for ≥2 vs <2 mismatches is 3.04, but cohort-stratified OR is **1.16** because multi-mismatch-heavy cohorts (33665637: 93%, 38244726: 98%, 40273911: 86%) also have high base rates (47%, 65%, 33%). Raw anchor-vs-TCR-face rates (20% vs 18%) carry the same confounding.

### Second-generation development ranking

Run after registering [Second generation](#second-generation-a-sealed-set-for-the-novelty-hypothesis) on the 13 neoepitope development cohorts under the identical model:

| Candidate | OR/SD (95% CI) | z | p (Bonf., 4 tried) | Cohorts + | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| `nn_full_whole` | 1.21 (1.05-1.40) | +2.70 | 0.003 (0.01) | 100% (7) | passes |
| `mismatch_whole` | 1.11 (0.98-1.27) | +1.65 | 0.050 (0.20) | 83% (6) | passes |
| `novel_2plus` | 1.11 (0.98-1.26) | +1.65 | 0.049 (0.20) | 50% (6) | fails the 60% sign gate |
| `novel_log` | 1.04 (0.91-1.19) | +0.60 | 0.276 (1.00) | 67% (6) | fails z |

`novel_2plus` is unstable within cohorts (per-cohort coefficients −0.70 to +5.45), failing the sign gate; `nn_full_whole` (per-cohort +0.13 to +0.53) is selected again, making `confirm2` a replication test of `nn_full_whole`.

## Selection committed

Viral: none. Neoepitope: `nn_full_whole` recorded in `SELECTED_CANDIDATES` (`scripts/benchmark_foreignness_choices.py`) before opening only the neoepitope holdout (TESLA PMID 33038342 + cohort 31511069, after 7-mer overlap removal). `--stage holdout --dry-run` on development rows reproduced development estimates to six decimals without reading holdout data.

## Holdout result: not confirmed

Run once at 23:39 on 2026-10-15 after commit `d801c9d` (`--stage holdout --selection-is-committed`; neoepitope only). Dropping 84/1,688 7-mer-overlapping rows left 1,604 pairs / 61 positives.

| Candidate | Odds ratio per SD (95% CI) | z (one-sided) | Required | Reading |
| --- | ---: | ---: | --- | --- |
| `nn_full_whole` | 0.90 (0.67-1.19) | -0.75 | z > 1.96 and OR >= 1.10 | **not confirmed; inconclusive** |

- Both holdout cohorts are negative (TESLA −0.05, 39 pos; 31511069 −0.20, 22 pos). Upper CI (1.19) does not exclude OR ≥ 1.10 (80%-power detectable OR = 1.51), so the verdict is *inconclusive*. Development (log OR 0.19 ± 0.07) vs holdout (−0.11 ± 0.15) differs by z ≈ 1.85, consistent with winner's curse across 26 candidates.
- **Inputs-only post-hoc note:** holdout sequences are 94.0% 1-mismatch and 4.6% (74) ≥2-mismatch (vs 13.6% in development; score SD 0.34 vs 0.45), but because the within-cohort ≥2-mismatch OR in development is only 1.16, sequence mix does not explain the miss.
- **Implication:** no definition is validated; neoepitope holdout 1 is spent for `nn_full_whole`, while the viral holdout (including 21,419-pair vaccinia) stays sealed.

## Second generation: a sealed set for the novelty hypothesis

Registered 2026-10-15 after holdout 1 was spent and before analyzing any outcome in `confirm2`.

- **Data (`confirm2`):** IEDB title search (neoantigen/neoepitope/frameshift/mutanome/mutated/mutant/somatic/fusion) returned 269 unregistered publications; 140 had ≥12 class-I rows, of which 116 passed title screening (`CONFIRM2_NEOEPITOPE_PMIDS`) and 24 were excluded (`CONFIRM2_EXCLUDED_PMIDS`). After standard filtering (33 positive-only, 19 with <5 of one outcome) and dropping 14 7-mer overlaps with development: **primary = 15 cohorts, 984 pairs, 197 positive** (19% 0-mismatch, 73% 1-mismatch, 8.4% / 83 pairs ≥2-mismatch); **inclusive sensitivity (≥1 each) = 34 cohorts, ~1,500 pairs, ~340 positive** (descriptive only).
- **Power (primary, one-sided α = 0.025, 0–25% covariate loss):**

| True odds ratio per SD | 1.1 | 1.2 | 1.3 | 1.5 |
| --- | ---: | ---: | ---: | ---: |
| Power | 12%-14% | 32%-40% | 57%-69% | 91%-97% |

- **Candidates (`G2_EVALUATED`), selection & confirmation:** scored on development neoepitopes only: `nn_full_whole`, `mismatch_whole`, `novel_2plus` (≥2 mismatches), `novel_log` (`log(1 + mismatches)`). Identical selection rule (ties: `nn_full_whole` → `mismatch_whole` → new) and confirmation rule (`--stage confirm2`, one-sided z > 1.96 and OR ≥ 1.10).

## Second sealed set: not confirmed

Run once at 23:53 on 2026-10-15 after commit `74c249c` (`--stage confirm2 --selection-is-committed`; 22/1,511 7-mer overlaps dropped):

| Analysis | Cohorts | Pairs (positive) | Odds ratio per SD (95% CI) | z (one-sided) | Reading |
| --- | ---: | ---: | ---: | ---: | --- |
| **Primary**: at least 5 of each outcome | 15 | 984 (197) | 1.09 (0.85-1.40) | +0.67 | inconclusive |
| Inclusive sensitivity: at least 1 of each | 34 | 1,489 (335) | 1.14 (0.92-1.41) | +1.18 | inconclusive |

`nn_full_whole` is **not confirmed** (80%-power detectable OR ≈ 1.43; only 3 cohorts large enough for standalone reporting).

### Synthesis of the confirmatory evidence (post hoc)

Inverse-variance pool of both independent confirmatory sets:

| Evidence | Odds ratio per SD (95% CI) | z |
| --- | ---: | ---: |
| Development, 13 cohorts (best of 26 chosen here, so optimistic) | 1.21 (1.05-1.40) | +2.70 |
| First holdout, TESLA + 31511069 | 0.90 (0.67-1.19) | -0.75 |
| Second sealed set, primary | 1.09 (0.85-1.40) | +0.67 |
| **Pool of the two confirmatory results, primary** | **1.00 (0.83-1.21)** | +0.01 |
| Pool of the two confirmatory results, inclusive | 1.05 (0.88-1.24) | +0.50 |

Development vs confirmatory pool differs by z = 1.6. Confirmatory data are consistent with null and exclude effects > ~1.2/SD at 95% CI (small effects ≤ 1.2/SD are not excluded). Both neoepitope sealed sets are spent for `nn_full_whole`; viral holdout remains sealed.

## Third generation: a composition feature, not foreignness

Registered 2026-10-15 after both neoepitope sets were analyzed and before touching any sealed set for this hypothesis. Tests TCR-face F/W/Y share (`tcr_face_aromatic_fraction`, P3..P-omega−1; cf. Calis et al., PLoS Comput Biol 2013) — a composition feature, **not** foreignness — adjusted for hydropathy and all protocol covariates.

**Development ranking** (2 candidates; optimistic because selected after covariate inspection):

| Domain | Candidate | OR/SD (95% CI) | z | Cohorts + |
| --- | --- | ---: | ---: | ---: |
| viral | aromatic share | 1.26 (1.16-1.38) | +5.48 | 83% (18) |
| viral | hydropathy | 1.07 (1.00-1.15) | +2.03 | 61% (18) |
| neoepitope | aromatic share | 1.24 (1.09-1.40) | +3.34 | 100% (6) |
| neoepitope | hydropathy | 1.09 (0.95-1.24) | +1.19 | 43% (7) |

- **Pre-specified tests** (confirmed iff one-sided z > critical value and OR ≥ 1.10/SD, judged separately per domain):
  - *viral:* unopened viral holdout (vaccinia Dryvax + 8 hashed cohorts, 7-mer overlaps dropped), one-sided α = 0.025.
  - *neoepitope:* holdout 1 + `confirm2` combined (primary ≥5 each; inclusive sensitivity descriptive), α halved to 0.0125 for reuse.
- **Power (0–25% covariate loss, OR/SD):**

| | 1.10 | 1.15 | 1.25 | 1.35 |
| --- | ---: | ---: | ---: | ---: |
| Viral, alpha 0.025 | 30%-38% | 56%-68% | 92%-97% | 99%-100% |
| Neoepitope, alpha 0.0125 | 11%-14% | 22%-30% | 55%-69% | 83%-92% |

## Third generation result: the aromatic share is not confirmed

Run once at 23:58 on 2026-10-15 after commit `3af60fe` (`--stage confirm3 --selection-is-committed`, adjusted for hydropathy):

| Domain | Sealed data | Cohorts | Pairs (positive) | Odds ratio per SD (95% CI) | z | Needed | Reading |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| viral | Vaccinia Dryvax and the hashed holdout cohorts | 7 | 21,300 (243) | 1.01 (0.82-1.24) | +0.09 | 1.96 | inconclusive |
| neoepitope | First holdout and second sealed set | 17 | 2,588 (258) | 0.99 (0.83-1.19) | -0.07 | 2.24 | inconclusive |

- Inclusive sensitivity agrees (viral 1.01 [0.82–1.24]; neoepitope 0.98 [0.83–1.16]); 80%-power detectable OR ≈ 1.34 (viral) and 1.30 (neoepitope).
- **Vaccinia dominance:** after dropping 1,063 overlaps, vaccinia Dryvax contributes 20,935/21,300 viral pairs and 118/243 positives (coef +0.04 ± 0.13), so the viral test reflects a pooled predicted-binder ELISPOT screen rather than natural-protein donor cohorts.
- **Development vs sealed:** estimates disagree by z = 2.0 (viral) and 1.9 (neoepitope; sealed CIs still include 1.2). Exploratory development-only checks show internal consistency (leave-one-cohort-out OR 1.25–1.30; 15/18 viral cohorts positive, RE OR 1.28; non-coronavirus 1.37 z = +4.9 vs coronavirus 1.21 z = +3.6; single-cohort peptides 1.30 z = +4.1), leaving study design, post-covariate selection inflation, or between-study heterogeneity as untested hypotheses.

## Deviations

Logged chronologically; none alters a registered rule:

1. Added `--dry-run` and domain-selection gating before running development so bugs cannot open sealed sets.
2. Computed development mismatch-count tables post-selection (exploratory; did not change selection).
3. Computed holdout 1 sequence mismatch spread post-hoc from inputs only (no outcomes read) to characterize power.
4. Registered `confirm2`, novelty candidates, and inclusive sensitivity after holdout 1 was spent and before ranking/scoring `confirm2`.
5. Cohort-stratified mismatch re-examination showed the raw novelty contrast was cohort-mix confounding; earlier exploratory statements were withdrawn when committing the second selection.
6. Pooled both neoepitope confirmatory results post-hoc (descriptive; standalone verdicts unchanged).
7. Registered third-generation aromatic-share test after foreignness analyses, halving neoepitope α to 0.0125 and opening the viral holdout for the first time.
8. Ran post-hoc development diagnostics (leave-one-cohort-out, coronavirus split, peptide-reuse split) and descriptive sealed per-cohort breakdowns; verdicts unchanged and sealed sets spent for this hypothesis.
