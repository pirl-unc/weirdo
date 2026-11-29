# Viral T-cell response benchmark

`scripts/benchmark_viral_tcell.py` evaluates peptide foreignness definitions on exact-HLA viral T-cell assays across two strictly separate halves (neither produced a usable foreignness predictor; the pre-registered score did **not** validate):

- **Discovery:** three SARS-CoV-2 studies used for open hypothesis generation.
- **Validation:** two held-out cohorts testing one score, direction, caliper, and two comparisons nominated in commit `3c40e4d` before fetching validation exports, under a decision rule written afterwards ([Timeline and deviations](#timeline-and-deviations)).

Foreignness scores are allele-independent (describing self-similarity only; downstream models combine them with presentation). Evaluation adds presentation and antigen context via:

1. MHCflurry presentation scoring per peptide/HLA pair;
2. within-HLA, presentation-caliper-matched, and within-(HLA, source-species) AUC comparisons;
3. 5-fold peptide-grouped response models testing incremental AUC beyond MHCflurry presentation + HLA fixed effects;
4. one-sided within-stratum label permutation tests (per-stratum deterministic RNG streams on sorted rows; empty strata omitted from the null; separate `--seed` and `--permutation-seed`; Monte-Carlo SE reported).

## Reproduce the analysis

```bash
python -m pip install -e '.[benchmark]'
mhcflurry-downloads fetch models_class1_presentation
python scripts/benchmark_viral_tcell.py \
  --swissprot-sequences data/swissprot-sequences.csv \
  --per-category 5000 --permutations 50000 --bootstrap 4000 \
  --seed 42 --permutation-seed 1
```

50,000 permutations hold Monte-Carlo SE near 0.001 at p = 0.05 (vs ~0.005 at 2,000 draws). IEDB exports download via [datacache](https://github.com/openvax/datacache) with provenance receipts; outputs write to ignored `data/viral-tcell-benchmark/report.json` and `scored-assays.csv`. The run below used MHCflurry 2.3.14 (2.3.0 weights) across 2,042 deduplicated assays, 1,597 unique peptides, and 51 alleles.

## Cohorts

Cohorts (not PMIDs) are the unit of analysis — the two yellow fever papers share one laboratory and peptide panel and are merged/deduplicated:

| Cohort | Role | Design | Assays (pos/neg) |
| --- | --- | --- | ---: |
| [36254196](https://pmc.ncbi.nlm.nih.gov/articles/PMC9568370/) | discovery | SARS-CoV-2 direct ex-vivo tetramers in convalescent donors | 93 (49/44) |
| [35484232](https://pmc.ncbi.nlm.nih.gov/articles/PMC9064790/) | discovery | SARS-CoV-2 IFN-γ after short-term restimulation, infected and mRNA-vaccinated | 152 (66/86) |
| [33521695](https://pmc.ncbi.nlm.nih.gov/articles/PMC7837622/) | discovery | SARS-CoV-2 direct ex-vivo convalescent responses; positives only | 523 (523/0) |
| yellow fever 17D ([28386132](https://pubmed.ncbi.nlm.nih.gov/28386132/), [32983097](https://pubmed.ncbi.nlm.nih.gov/32983097/)) | validation | Direct ex-vivo multimer screen of predicted binders in YF-17D vaccinees, 43 alleles | 363 (131/232) |
| multi-virus concise set ([38608022](https://pubmed.ncbi.nlm.nih.gov/38608022/)) | validation | T-cell activation against a curated multi-virus epitope panel in unimmunized healthy donors, 25 alleles, 29 IEDB source species | 911 (254/657) |

- PMID 33521695 is positives-only (coverage only). In PMID 38608022, pMHC multimer binding rows (928/929 positive) are excluded so only T-cell activation enters.
- Graded IEDB positives (`Positive-High/Intermediate/Low`) collapse to one positive class; repeat peptide/HLA assays retain all distinct provenance values, and outcome/species conflicts are dropped (1 in YF-17D, 1 in 35484232 infected). Source-species stratification maps "Yellow fever virus 17D" and "Yellow fever virus" to one species and drops 1 unannotated row.

## Foreignness definitions

Trained on one randomly sampled 8–14mer per SwissProt protein (80/20 organism-stratified split; never trained on T-cell outcomes). TCR-face representation uses P3..PΩ−1 (excluding P2 and C-terminal anchors) in fixed positional bins plus composition and length:

| Definition | Representation | Training objective |
| --- | --- | --- |
| Multiclass MLP posterior | Whole peptide | Ten SwissProt organism categories, converted to `1 - P(human)`, pathogen-vs-self, or virus-vs-human scores |
| Logistic regression | Whole peptide or TCR face | Bacteria/virus versus human/mammal/rodent |
| Small MLP | TCR face | Bacteria/virus versus human/mammal/rodent |
| Constrained Extra Trees | TCR face | Bacteria/virus versus human/mammal/rodent |
| Logistic regression | TCR face | Virus versus human |
| Nearest-human distance | TCR face | Minimum normalized BLOSUM62 distance to a deterministic, length-matched human reference |
| Residue log odds | TCR face | Smoothed virus-versus-human amino-acid log odds |
| Human 3-mer/4-mer surprisal | TCR face | Rarity under every human SwissProt protein; no viral training data |

- Binary SwissProt validation AUCs were 0.591–0.619 (10-class MLP accuracy 0.133). Nearest-human and surprisal scores use zero viral training data.
- **Sampling caveat:** the deterministic human reference (142,897 peptides, one window per length per human protein) samples ~0.18% of the ~11.2M human windows per length; the pre-registration uses this definition as nominated, and the post-hoc exact search below shows that searching all windows does not rescue it.

## Discovery result

No definition showed repeatable enrichment after presentation conditioning. Nearest-human BLOSUM62 TCR-face distance was the sole weak lead (within-HLA AUC 0.591 and 0.620 in infected cohorts, near null after matching in direct ex-vivo 36254196, inflated in 31 non-independent restimulated pairs in 35484232, and reversed in vaccinated donors; ΔCV-AUC −0.009, +0.006, −0.005):

| Cohort | MHCflurry presentation AUC | Nearest-human AUC | Within-HLA AUC | Matched AUC (0.1) | Matched AUC (0.05) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 36254196, infected | 0.699 | 0.537 | 0.591 | 0.533 (167 pairs) | 0.518 (110 pairs) |
| 35484232, infected | 0.637 | 0.619 | 0.620 | 0.821 (56 pairs) | 0.903 (31 pairs) |
| 35484232, vaccinated | 0.432 | 0.475 | 0.357 | 0.348 (56 pairs) | 0.520 (25 pairs) |

Surprisal scores were null and learned classifiers scored mostly <0.5 in infected cohorts. Nearest-human TCR-face distance was nominated as the least weak candidate in commit `3c40e4d`.

## Pre-registered validation

Recorded under `validation_prespecification` in `report.json`:

- **score:** `nearest_human_blosum62_tcr`, **direction:** higher predicts positive;
- **comparisons:** within-HLA AUC and presentation-matched AUC (0.1 percentile-point caliper);
- **inference:** one-sided within-stratum label permutation, 50,000 draws, α = 0.05;
- **decision:** validated iff *both* comparisons exceed 0.5 with p < α in *every* validation cohort (human-surprisal scores are secondary context only).

### Timeline and deviations

Git-committed before numbers existed (not externally registered), staged as follows (mirrored in `report.json` `provenance`):

| Stage | What was fixed | When |
| --- | --- | --- |
| Nominated | Score and TCR-face definition, direction, 0.1 caliper, within-HLA and presentation-matched AUC | Commit `3c40e4d`, 14:58 on 2026-10-15, mirrored in an issue #8 comment a minute later; the first validation export was fetched at 15:00 |
| Written before any validation score, after inspecting cohort sizes, alleles and overlap | α = 0.05, the one-sided permutation test, the every-cohort conjunction, merging the two yellow fever papers, excluding binding-only readouts | Same session as the first validation run |
| Changed after validation results were visible | Permutation draws raised from 2,000 to 50,000 and per-stratum random streams introduced | After a code review showed the 2,000-draw p-value near α depended on the permutation seed and a batching parameter |

The draw-count change is a real post-visibility deviation (verdict unaffected: yellow fever fails at any draw count).

### Outcome: not validated

| Cohort | Score | Within-HLA AUC (p) | Matched AUC (p) | Same HLA **and** species (p) |
| --- | --- | ---: | ---: | ---: |
| yellow fever 17D | MHCflurry presentation | 0.809 | 0.677 | 0.677 |
| yellow fever 17D | **nearest-human (primary)** | 0.478 (0.687) | 0.527 (0.310) | 0.527 (0.310) |
| yellow fever 17D | human 3-mer surprisal | 0.498 (0.517) | 0.444 (0.845) | 0.444 (0.848) |
| yellow fever 17D | human 4-mer surprisal | 0.483 (0.644) | 0.449 (0.820) | 0.449 (0.823) |
| multi-virus set | MHCflurry presentation | 0.604 | 0.508 | 0.478 |
| multi-virus set | **nearest-human (primary)** | 0.564 (0.013) | 0.561 (0.050) | 0.531 (0.274) |
| multi-virus set | human 3-mer surprisal | 0.557 (0.023) | 0.575 (0.020) | 0.544 (0.199) |
| multi-virus set | human 4-mer surprisal | 0.545 (0.059) | 0.564 (0.041) | 0.551 (0.161) |

Monte-Carlo SEs: 0.0005–0.0021 (50,000 draws). Pair counts: yellow fever 1,420 within-HLA / 405 matched; multi-virus 38,261 within-HLA / 7,547 matched / 813 same-HLA+species.

- **Verdict (`validated = false`):** yellow fever fails decisively; multi-virus clears within-HLA (p = 0.013) and lands on the boundary for matched (p = 0.0499 ± 0.0010, `resolved_at_alpha = false`, flagged in `cohorts_with_a_p_value_within_monte_carlo_error_of_alpha`).
- **Sensitivity & secondary scores:** multi-virus matched AUC is stable across calipers 0.02–0.25 (0.556–0.561) and drops to 0.531 (p = 0.27) on the 813 same-HLA+species pairs (small sample; an earlier composition-only reading of that drop is withdrawn in light of the all-rows models below). Human 3-mer surprisal reaches p = 0.020 in multi-virus, but minimum Bonferroni p across the 24 secondary/post-hoc tests is 0.45.
- **Conditional CV & learned models:** adding the primary score changed CV-AUC by −0.007 (YF) and +0.004 (multi-virus; 9/12 definitions positive across all 5 folds at +0.001 to +0.010; multiclass posteriors −0.003 to +0.001). Learned classifiers reached matched AUC 0.607 (Extra Trees) and 0.630 (virus-vs-human logistic) in YF (flaviviruses held out) — reversing their <0.5 discovery direction — and carry family leakage on multi-virus. Presentation remains the only strong, repeatable predictor (within-HLA AUC 0.809 YF, 0.605 multi-virus).

## Post-hoc analyses

Added after viewing validation results (pre-registered `report.json` numbers verified bit-for-bit unchanged). Uses fixed effects (rare allele/species levels <10 rows pooled) with cluster-robust SEs.

### Overlapping peptides are not independent

Single-linkage 7-mer clustering collapses YF from 250 peptides to 164 clusters and multi-virus from 826 to 697. Cluster bootstrap (4,000 resamples; min detectable AUC at one-sided α = 0.05, 80% power):

| Cohort | Pre-registered comparison | AUC [95% cluster CI] | Permutation p | Cluster-bootstrap p | Min. detectable AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| yellow fever | within-HLA | 0.478 [0.370, 0.583] | 0.687 | 0.650 | 0.635 |
| yellow fever | matched | 0.527 [0.388, 0.663] | 0.310 | 0.345 | 0.672 |
| multi-virus | within-HLA | 0.564 [0.507, 0.623] | 0.013 | 0.016 | 0.574 |
| multi-virus | matched | 0.561 [0.491, 0.634] | 0.0499 | 0.041 | 0.590 |

YF excludes large effects (≥0.64–0.67) but not modest ones; multi-virus matched CI includes 0.5.

### An exact self reference does not rescue the score

Exhaustive search over all ~11.2M human windows per length (`nearest_human_full_blosum62_tcr`) and soft-max variant (`soft_nearest_human_full_blosum62_tcr`, temperature 1; unit-tested against brute force):

| Cohort | Score | Within-HLA AUC | Matched AUC [cluster CI] | Permutation p (Bonferroni) |
| --- | --- | ---: | ---: | ---: |
| yellow fever | sampled reference (pre-registered) | 0.478 | 0.527 [0.388, 0.663] | 0.310 |
| yellow fever | exact, all windows | 0.468 | 0.498 [0.368, 0.624] | 0.517 (1.0) |
| yellow fever | soft, all windows | 0.488 | 0.553 [0.423, 0.679] | 0.168 (1.0) |
| multi-virus | sampled reference (pre-registered) | 0.564 | 0.561 [0.491, 0.634] | 0.0499 |
| multi-virus | exact, all windows | 0.538 | 0.557 [0.486, 0.628] | 0.058 (1.0) |
| multi-virus | soft, all windows | 0.546 | 0.576 [0.502, 0.649] | 0.019 (0.45) |

Exact nearest-self is weaker than the 0.18% sample in multi-virus and null in YF.

### Composition baselines

Self-free heuristics (TCR-face Kyte-Doolittle hydropathy, F/W/Y aromatic fraction, and out-of-sample discovery-trained composition model):

| Cohort | Baseline | Within-HLA AUC | Matched AUC [cluster CI] |
| --- | --- | ---: | ---: |
| yellow fever | hydropathy | 0.421 | 0.421 [0.300, 0.553] |
| yellow fever | aromatic fraction | 0.569 | 0.585 [0.466, 0.696] |
| yellow fever | discovery-trained composition | 0.522 | 0.514 [0.390, 0.645] |
| multi-virus | hydropathy | 0.556 | 0.574 [0.502, 0.642] |
| multi-virus | aromatic fraction | 0.556 | 0.565 [0.496, 0.636] |
| multi-virus | discovery-trained composition | 0.545 | 0.529 [0.455, 0.605] |

Hydropathy and aromatic fraction match the pre-registered score in multi-virus (hydropathy flips sign in YF; foreignness scores correlate moderately: Spearman 0.33–0.44 with aromatic fraction, ≈ −0.15 with hydropathy, 0.4–0.55 among themselves).

### All rows, with allele, species and composition adjusted

Cluster-robust logistic regression across all rows (logit MHCflurry presentation + allele/species fixed effects; standardized OR/SD; one-sided p, Bonf. ×14 scores):

| Cohort | Score | OR/SD, `p` (Bonf.) with species | OR/SD, `p` (Bonf.) plus baselines |
| --- | --- | ---: | ---: |
| multi-virus | sampled reference (pre-registered) | 1.25, 0.006 (0.079) | 1.21, 0.019 (0.27) |
| multi-virus | human 3-mer surprisal | 1.27, 0.004 (0.057) | 1.23, 0.024 (0.34) |
| multi-virus | virus-vs-human residue log odds | 1.32, 0.001 (0.018) | 1.26, 0.015 (0.21) |
| multi-virus | exact, all windows | 1.10, 0.132 (1.0) | 1.06, 0.258 (1.0) |
| multi-virus | soft, all windows | 1.12, 0.095 (1.0) | 1.08, 0.215 (1.0) |
| yellow fever | sampled reference (pre-registered) | 1.19, 0.136 (1.0) | 0.94, 0.614 (1.0) |
| yellow fever | exact, all windows | 1.22, 0.103 (1.0) | 1.03, 0.438 (1.0) |
| yellow fever | soft, all windows | 1.33, 0.042 (0.59) | 1.11, 0.314 (1.0) |

Standalone baselines in the same model: multi-virus aromatic OR 1.29 (p = 0.001), hydropathy 1.17 (p = 0.047); YF hydropathy 0.72, aromatic 1.26 (p = 0.067); discovery composition model adds nothing.

### What the post-hoc analyses support

- **Not validated:** fails decisively in yellow fever (though YF only excludes AUC ≥ 0.64).
- **Multi-virus signal:** modest association (OR ~1.2–1.3/SD) surviving allele/species/baseline adjustment, but fails multiple-testing correction, does not replicate in YF, and is shared across cheap rarity heuristics while **exact** nearest-self shows almost none of it.
- **Composition account:** earlier composition-only claim is withdrawn; models neither confirm nor rule out composition, and aromatic fraction is competitive.
- **Next directions:** presented-self references (e.g. HLA Ligand Atlas), per-allele anchor masks, hierarchical random effects, and matched variant/WT-mutant pairs.

## Leakage and independence controls

- Excluded 418 coronavirus-mnemonic and 126 flavivirus-mnemonic SwissProt proteins from viral training (full homology clustering tracked in [weirdo #6](https://github.com/pirl-unc/weirdo/issues/6)).
- Removed 1 assay peptide overlapping the training sample and 13 validation rows overlapping discovery peptides.
- Foreignness models never see T-cell outcomes; per-organism RNG seeding prevents viral exclusions from perturbing the human reference.
- **Eligibility funnel (`excluded_iedb_rows_by_reason`):** 5,447 raw IEDB rows → −2,253 ineligible (non-exact-HLA/non-class-I/non-canonical 8–14mer/unclassified), −929 binding-only, −1 missing species → 2,264 eligible → 2,042 analyzed after deduplication, 2 conflicts, and 13 discovery overlaps.

## Interpretation limits

- MHCflurry presentation uses peptide-only processing (no reliable source-protein flanks across all IEDB rows).
- Assays measure T-cell recognition of supplied pMHC or restimulated peptides, not guaranteed natural processing/presentation, with binder-ascertainment bias and differing negative meanings (YF = unrecognized predicted binders; multi-virus = unrecognized confirmed stable pMHC; neither rules out sub-threshold responses).
- Open gaps are tracked in [weirdo #4](https://github.com/pirl-unc/weirdo/issues/4), [#5](https://github.com/pirl-unc/weirdo/issues/5), [#7](https://github.com/pirl-unc/weirdo/issues/7), and [#8](https://github.com/pirl-unc/weirdo/issues/8).
