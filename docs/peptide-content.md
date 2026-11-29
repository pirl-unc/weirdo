# Variable-length peptide-content model

Experimental, opt-in model scoring complete 8–15mer peptides (distinct from the older `swissprot-categories` 8mer-window model).

## Outputs

- **Heads:** 10 coarse taxonomy heads (`viruses`, `bacteria`, `archaea`, `fungi`, `plants`, `protists`, `invertebrates`, `fish`, `non_mammalian_tetrapods`, `mammals`) plus 3 nested diagnostic heads (`human`, `mouse`, `dog`). Each is an independent BCE sigmoid (not softmax; peptides in multiple taxa get multiple positive labels; cross-fold exact matches are excluded before train/eval).
- **Default summaries** (bounded ranking scores, not calibrated posteriors, since training examples are balanced across strata and lengths):

```text
microbial_like = max(viruses, bacteria, archaea, fungi, protists)
self_like = max(the caller's selected self categories)
microbial_foreign_like = microbial_like * (1 - self_like)
```

- **Host policies & exact-self override:** learned self bundles are `("mammals", "human")`, `("mammals", "mouse")`, `("mammals", "dog")`, and `("mammals",)` for cat/rat. Pass `exact_self_hits=[...]` from a pinned host proteome lookup to force `exact_self_hit=True` and zero learned foreignness. Policy definitions are stored in `scores.attrs["score_policy_definition"]` ([Versioned score policies](score-policies.md); custom tuples are labeled `custom-unversioned`):

```python
from weirdo import predict_peptide_content

scores = predict_peptide_content(
    ["SIINFEKL", "GILGFVFTL"],
    score_policy="human-microbial-content-v1",  # or "mouse-microbial-content-v1"
)
```

## Corpus and split

SwissProt v1 corpus: 569,516 proteins (205,866,895 aa), split 70/15/15 by protein mnemonic family. Candidate 8–15mers are sampled roughly evenly by category and length, relabeled across every protein in their fold, and dropped if present in another fold (removing 101,160 cross-fold candidates → 799,357 train / 153,159 val / 150,807 test).

| Category | Unique NCBI taxa | Proteins | Amino acids |
| --- | ---: | ---: | ---: |
| viruses | 2,703 | 17,320 | 7,860,752 |
| bacteria | 3,247 | 335,891 | 105,368,988 |
| archaea | 233 | 19,708 | 5,710,974 |
| fungi | 807 | 36,360 | 18,390,340 |
| plants | 2,344 | 44,402 | 16,733,771 |
| protists | 195 | 6,560 | 3,461,461 |
| invertebrates | 1,597 | 22,708 | 8,119,214 |
| fish | 460 | 6,014 | 2,302,214 |
| non-mammalian tetrapods | 943 | 12,865 | 4,288,901 |
| mammals | 1,910 | 67,688 | 33,630,280 |

- *Taxa* = distinct NCBI taxon IDs in SwissProt (strains/subspecies count separately).
- Nested reviewed counts are human- and mouse-heavy: 20,422 human (11,392,335 aa), 17,155 mouse (9,733,237 aa), and only 847 dog (386,387 aa, vs UniProt `UP000805418`'s 20,987 genes / 43,615 proteins). Use `mammals` as the safer fallback for dog/cat in v1.

### Proposed balanced taxonomy (v2)

Proposed 19-leaf mutually exclusive schema (not yet bundled; parent scores like `bacteria_like` and `mammals_like` use `max`, preserving nested `human`/`mouse`/`dog` diagnostic heads and optional `laurasiatheria` roll-up).

Bacterial split (~20M aa ceiling; hierarchical order: Enterobacterales before other Gammaproteobacteria, then Alphaproteobacteria before other Pseudomonadota; `other_bacteria` holds remaining phyla/Bacillota; `bacteria_like = max(seven leaves)`):

| Proposed bacterial leaf | Unique NCBI taxa | Proteins | Amino acids |
| --- | ---: | ---: | ---: |
| `enterobacterales` | 306 | 63,270 | 19,541,142 |
| `other_gammaproteobacteria` | 482 | 59,950 | 18,839,311 |
| `alphaproteobacteria` | 352 | 35,475 | 11,037,821 |
| `other_pseudomonadota` | 357 | 40,419 | 12,562,068 |
| `bacilli` | 522 | 55,794 | 17,561,382 |
| `actinomycetota` | 520 | 24,691 | 8,228,218 |
| `other_bacteria` | 708 | 56,292 | 17,599,046 |

Mammalian partition in reviewed-only SwissProt (`carnivora` sparsity reflects SwissProt curation — Laurasiatheria has 858 taxa / 11,674 proteins / 4,347,314 aa, dominated by 8,973 artiodactyl proteins):

| Candidate mammalian leaf | Unique NCBI taxa | Proteins | Amino acids |
| --- | ---: | ---: | ---: |
| `primates` | 238 | 27,194 | 14,068,551 |
| `glires` | 626 | 28,054 | 14,984,497 |
| `carnivora` | 175 | 1,696 | 649,057 |
| `other_mammals` | 871 | 10,744 | 3,928,175 |

V2 draws one complete UniProt reference proteome per species (reviewed + unreviewed), keeping full proteomes for conservative exact-self lookup while deduplicating/sampling-balancing (~20M aa budget/leaf) for training:

| Host | UniProt reference proteome | Annotated genes | Protein sequences | Amino acids |
| --- | --- | ---: | ---: | ---: |
| dog | [UP000805418](https://www.uniprot.org/proteomes/UP000805418) | 20,987 | 43,615 | 26,920,080 |
| cat | [UP000823872](https://www.uniprot.org/proteomes/UP000823872) | 19,324 | 58,973 | 38,470,872 |
| mouse | [UP000000589](https://www.uniprot.org/proteomes/UP000000589) | 21,860 | 54,855 | 23,132,845 |
| rat | [UP000002494](https://www.uniprot.org/proteomes/UP000002494) | 21,471 | 52,824 | 32,555,332 |

```bash
weirdo data reference-proteome --list
weirdo data reference-proteome dog
weirdo data reference-proteome cattle  # Bos taurus; cow and bovine are aliases
weirdo data reference-proteome --proteome UP000009136  # any explicit accession
weirdo data reference-proteome --manifest --dry-run
weirdo data reference-proteome --manifest --group mammals
weirdo data reference-proteome --manifest  # all 544 FASTAs; resumable
```

- Frozen manifest `weirdo/reference_proteome_manifests/reference-proteomes-v1.yaml` pins 32 mammalian + 512 viral proteomes (128 per realm: Riboviria, Duplodnaviria, Varidnaviria, Monodnaviria), fetched via `datacache` with SHA-256 summaries. Do not union a reference proteome with SwissProt for the same species; `pyensembl` remains an optional auxiliary layer.
- Corpus builder: `scripts/reference_proteome_data.py build --reference-dir ~/.weirdo/downloads/reference-proteomes --out <directory>` (creates virus/realm, mammal/leaf, and human/mouse/dog/cat/cattle heads; Modal workflow: `modal run scripts/train_peptide_content_modal.py --stage reference-all`).

## Architecture comparison

Whole-peptide test AUCs (`microbial_foreign_like` separates microbial-only from mammal-only peptides):

| Architecture | Mean category AUC | `microbial_foreign_like` AUC |
| --- | ---: | ---: |
| composition MLP | 0.613 | 0.659 |
| residue CNN | 0.616 | 0.666 |
| small transformer | 0.617 | 0.654 |
| frozen ESM-2 8M | 0.625 | 0.665 |
| fine-tuned ESM-2 8M | **0.625** | **0.673** |

- Dependency-free composition MLP ships bundled; Torch/ESM artifacts stay separate.
- Fine-tuned ESM-2 `microbial_foreign_like` AUC rises from 0.643 (8mers) to 0.697 (15mers), while individual category AUCs remain modest (mammals 0.648, human 0.618, mouse 0.612, dog 0.585) — complement exact host lookup rather than replacing it.

## Incremental immunogenicity evaluation

Taxonomy scores (never fit to T-cell outcomes) added to MHCflurry baselines in 5×5-fold peptide-cluster-grouped CV (1,000 cluster bootstrap CIs):

| Cohort and MHC baseline | Baseline AUC | With fine-tuned ESM | Delta AUC (95% CI) |
| --- | ---: | ---: | ---: |
| broad neoepitope, presentation | 0.8801 | 0.8796 | -0.0005 (-0.0008, -0.0003) |
| broad infection, presentation | 0.7422 | 0.7420 | -0.0003 (-0.0005, -0.0001) |
| registered viral validation, presentation | 0.6619 | 0.6647 | +0.0028 (-0.0052, +0.0111) |
| registered viral validation, affinity | 0.6367 | 0.6454 | +0.0087 (-0.0037, +0.0219) |

Validation CIs cross zero and discovery had a negative delta: **not** validated as an immunogenicity predictor beyond MHC.

### Current complete-reference run

Built on `reference-proteomes-v1` (1,460,196 proteins, 865,882,189 aa from 32 mammalian + 511 contributing viral proteomes; 351,301 train / 52,802 val / 52,268 test peptides, excluding 1,076 unique validation peptides):

| Model | Mean taxonomy AUC | Foreignness AUC |
| --- | ---: | ---: |
| composition MLP | 0.6840 | 0.7555 |
| residue CNN | 0.6899 | 0.7557 |
| frozen ESM-2 8M | 0.6929 | 0.7592 |
| fine-tuned ESM-2 8M | **0.6956** | **0.7662** |

Prospective test (response coefficient fit on 768 discovery assays / 638 pos, frozen on 1,274 validation assays / 385 pos / 861 clusters):

| Content model added to MHCflurry presentation + HLA + cohort | Validation AUC | Delta AUC (200-draw cluster 95% CI) |
| --- | ---: | ---: |
| none (baseline) | 0.6129 | — |
| composition MLP foreignness | 0.6090 | -0.0040 (-0.0091, +0.0010) |
| residue CNN foreignness | 0.6084 | -0.0046 (-0.0105, +0.0017) |
| frozen ESM-2 8M foreignness | 0.6007 | -0.0123 (-0.0206, -0.0045) |

Retained as a calibration-failure diagnostic: SARS-CoV-2 discovery had inverted MHCflurry presentation AUC (~0.40 vs ~0.67 in validation), causing discovery-fitted coefficients to transfer with the wrong sign.

### Domain-robust reanalysis

Exploratory calibrator fit on broad development (validation peptides/clusters excluded) using continuous presentation, affinity, and processing features, applied once to registered validation:

| Content signal added | Validation AUC | Delta AUC | Cluster-bootstrap 95% CI |
| --- | ---: | ---: | ---: |
| none | 0.6690 | — | — |
| frozen ESM `virus_foreign_like` | 0.6717 | +0.0027 | -0.0022, +0.0069 |
| frozen ESM `p_viruses` | 0.6715 | +0.0025 | -0.0035, +0.0080 |
| frozen ESM `1 - p_mammals` | 0.6716 | +0.0026 | -0.0029, +0.0077 |
| fine-tuned ESM `virus_foreign_like` | 0.6709 | +0.0019 | -0.0048, +0.0082 |

- Coefficients are small and positive (+0.042 frozen ESM, +0.054 fine-tuned ESM), CIs cross zero, and all three definitions tie.
- Adding TCR-face chemistry lowers fine-tuned ESM's residual delta to +0.0013 (95% CI −0.0015, +0.0042); on HLA/presentation-matched pairs, ESM alone is 0.526 vs MHC+TCR 0.584 (augmented: 0.584). Keep Weirdo as a weak calibrated content prior; decisive self-vs-nonself testing requires matched human/self or WT/mutant neoepitope benchmarks.

### Where the assay data came from

Custom reproducible selections from [IEDB T-cell assay exports](https://query-api.iedb.org/docs/swagger/) (human exact-HLA class-I 8–14mers, binding-only removed, any-positive collapse; never used for training):

- **Broad development (exploratory):** 8,059 deduplicated peptide/HLA/cohort rows — 13 neoepitope cohorts (2,583 rows, 486 pos) + 31 infection cohorts (5,476 rows, 1,622 pos; mostly viral plus *T. cruzi* and *M. tuberculosis*).
- **Precommitted viral benchmark:** 2,042 rows — 768 discovery (638 pos) + 1,274 validation (385 pos; 13 discovery overlaps dropped; roles/direction/caliper git-committed before fetching validation, with permutation count later raised to cut Monte Carlo error):

| Role | Source | Observations | Positive | Negative | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| discovery | [PMID 36254196](https://pubmed.ncbi.nlm.nih.gov/36254196/) | 93 | 49 | 44 | SARS-CoV-2, direct ex-vivo tetramers |
| discovery | [PMID 35484232](https://pubmed.ncbi.nlm.nih.gov/35484232/) | 152 | 66 | 86 | SARS-CoV-2, short-term-restimulated IFN-gamma |
| discovery | [PMID 33521695](https://pubmed.ncbi.nlm.nih.gov/33521695/) | 523 | 523 | 0 | SARS-CoV-2 positives only; cannot support an AUC alone |
| validation | [PMIDs 28386132](https://pubmed.ncbi.nlm.nih.gov/28386132/) and [32983097](https://pubmed.ncbi.nlm.nih.gov/32983097/) | 363 | 131 | 232 | yellow-fever 17D, one laboratory/panel |
| validation | [PMID 38608022](https://pubmed.ncbi.nlm.nih.gov/38608022/) | 911 | 254 | 657 | multi-virus T-cell reactivity; binding-only rows removed |

### Does the model identify more “virus-y” viral peptides?

1. Taxonomy discrimination (`p(viruses)`): held-out AUC 0.610 for fine-tuned ESM-2 (real but weak).
2. Within-viral T-cell ranking (`virus_foreign_like = p(viruses) * (1 - p(mammals))`): mixed and CIs cross zero:

| Assay split | Baseline AUC | With `virus_foreign_like` | Delta AUC (95% CI) |
| --- | ---: | ---: | ---: |
| discovery | 0.9255 | 0.9229 | -0.0027 (-0.0085, +0.0014) |
| validation | 0.6618 | 0.6639 | +0.0021 (-0.0069, +0.0106) |
| validation, source-species adjusted | 0.7137 | 0.7177 | +0.0040 (-0.0050, +0.0132) |
| broad infection development set | 0.7422 | 0.7424 | +0.0002 (-0.0007, +0.0012) |

Testing generalizable viral sequence content requires holding out entire viral families per cohort and ranking within source species and HLA.

### Count-aware matched-strata lockboxes

`scripts/tcell_stratified_eval.py` compares positive vs tested-negative counts (`n_positive_assays`, `n_negative_assays`, `n_assay_rows`, `n_subjects_tested`; count-less tables get `count_source=binary_outcome_fallback` with 1 tested assay) strictly within matched strata:

```text
(HLA, peptide length, presentation bin, processing bin,
 assay/cohort, exposure, source family)
```

- **Lockboxes & baseline:** builds two label-blind development lockboxes (held-out source families; held-out TCR-face similarity components requiring ≥2 shared 4-mers), audits external overlap without deleting rows, fits a regularized binomial GLM (splines for presentation/processing/affinity/length + HLA/cohort/exposure/source-family effects), and reports within-stratum PR-AUC, top-10%/20% lift, weighted calibration, and leakage-group bootstraps.

```bash
python scripts/tcell_stratified_eval.py \
  --development tmp/finetune-transfer-report-final/broad-development-transfer/development-scored.csv \
  --validation tmp/finetune-transfer-report-final/broad-development-transfer/validation-scored.csv \
  --out tmp/tcell-stratified-v1 \
  --iedb-raw-dir data/viral-tcell-benchmark
```

- **WT/mutant pairing & outputs:** writes `stratified-development.csv`, `stratified-validation.csv`, `lockbox.csv`, `matched-pairs.csv`, and `report.json` under `tmp/tcell-stratified-v1`. Supply `--neoepitope-pairs pairs.csv` (`wild_type_peptide`, `mutant_peptide`, `hla`, optional `cohort`/`exposure` → `neoepitope-wt-mutant-pairs.csv`) or `--iedb-raw-dir` (extracts `related_object__name`/`assay_antigen__name` and flags WT assay availability; scored tables alone record zero pairs rather than substituting nearest-human peptides).

### Foreignness score families to test

Keep complementary score families separate and evaluate only after freezing the count-aware MHC baseline (with position-aware TCR-face chemistry, separate length/anchor terms, HLA Ligand Atlas / PRIME-style motifs, and non-monotonic self-distance options):

| Family | Construction | Main leakage/control |
| --- | --- | --- |
| exact self | exhaustive exact match in a pinned host reference proteome | selected-host lookup; exact hit overrides learned score |
| nearest self | minimum BLOSUM/PMBEC/physicochemical distance over every host peptide of the same length | exhaustive windows; HLA/length-matched decoys |
| TCR-face rarity | host-vs-pathogen log-odds, k-mer surprisal, or masked-LM likelihood on P3..PΩ-1 | hold out face components and source families |
| mutation contrast | mutant minus WT score, including substitutions at each TCR-facing position | paired HLA/length/presentation/processing assays |
| HLA-conditioned self distance | distance to the presented self ligand distribution for that HLA, not to the whole proteome | HLA Ligand Atlas or matched immunopeptidomics; avoid fixed P3..PΩ-1 alone |
| positive-selection coverage | similarity to the set of peptides likely to have driven thymic selection | report non-monotonic effects; do not assume “farther is always better” |
| protein-LM contrast | pseudo-log-likelihood or embedding distance under host versus pathogen/reference-family models | family-held-out calibration; keep taxonomy prevalence out of the target |

Reproducible audit (`scripts/audit_foreignness_definitions.py`, saved to `tmp/tcell-stratified-v1/foreignness-definition-audit.json`) on frozen validation after joint peptide-component exclusion (common-exposure = 705 pre-specified non-YFV rows; all CIs cross zero; `microbial_like` currently collapses to `viruses`):

| Added score | All validation ΔAUC | Common-exposure viruses ΔAUC |
| --- | ---: | ---: |
| `p_viruses` | +0.0017 | +0.0027 |
| `1 - p_mammals` | +0.0023 | +0.0031 |
| `1 - p_human` | +0.0016 | +0.0020 |
| `p_viruses × (1 - p_mammals)` | +0.0021 | +0.0029 |
| `p_viruses × (1 - p_human)` | +0.0017 | +0.0025 |

## Reproduction

- `scripts/peptide_content_data.py` — multi-label splits
- `scripts/train_peptide_content_models.py` — model training and evaluation
- `scripts/evaluate_peptide_content_immunogenicity.py` — grouped OOF T-cell evaluation
- `scripts/train_peptide_content_modal.py` — remote Modal orchestration
- `scripts/analyze_taxonomy_buckets.py` — v2 bacterial/mammalian bucket counts from SwissProt DAT files
