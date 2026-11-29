# API Reference

For reproducible downstream inference, use `weirdo.load_pretrained_model()` (`score`, `predict_categories`, `manifest`, `prediction_identity`); see the [stable integration contract](category-predictor.md#stable-integration-api). Scalar scores are experimental category summaries, not immune-response probabilities.

## High-Level API

### `weirdo.predict_categories`

```python
def predict_categories(
    peptides: Union[str, Sequence[str]],
    model: Optional[Union[str, BaseScorer]] = None,
    model_dir: Optional[str] = None,
    pathogen_categories: Optional[List[str]] = None,
    self_categories: Optional[List[str]] = None,
    aggregate: str = 'mean',
    combine: Union[str, Callable] = 'max',
) -> pandas.DataFrame
```

Per-category probabilities from the bundled `swissprot-categories` model by default. Returns one row per peptide with category columns, `pathogen_<combine>`, `self_<combine>`, and `foreignness` (`combine`: `'max'`, `'sum'`, or a callable reducing `(n_peptides, n_group)` → `(n_peptides,)`). See [Species-category predictor](category-predictor.md).

### `weirdo.predict_peptide_content`

```python
def predict_peptide_content(
    peptides: Union[str, Sequence[str]],
    model: Optional[Union[str, BaseScorer]] = None,
    model_dir: Optional[str] = None,
    self_categories: Optional[Sequence[str]] = None,
    microbial_categories: Optional[Sequence[str]] = None,
    exact_self_hits: Optional[Sequence[bool]] = None,
    score_policy: Optional[Union[str, ScorePolicy]] = None,
) -> pandas.DataFrame
```

Scores complete 8–15mers with the bundled experimental `peptide-content-v1` model (independent sigmoid category heads, plus `microbial_like`, `self_like`, and `microbial_foreign_like = microbial_like * (1 - self_like)`). `exact_self_hits` zeros learned foreignness on exact host hits. Defaults to `mammal-microbial-content-v1`; pass `human-microbial-content-v1`, `mouse-microbial-content-v1`, or `dog-microbial-content-v1` for species-aware policies (recorded in `df.attrs`). See [Variable-length peptide content](peptide-content.md) and [Versioned score policies](score-policies.md).

### Score-policy API

- `get_score_policy(policy_id)` → immutable `ScorePolicy`
- `list_score_policies(model_id=None)` → JSON-compatible policy definitions
- `apply_score_policy(probabilities, categories, policy, exact_self_hits=None)` → source, self, and scalar score arrays

### `weirdo.list_bundled_models`

- `list_bundled_models()` → bundled models (name, path, metadata, evaluation)

### `weirdo.score_peptide`

```python
def score_peptide(
    peptide: str,
    model: Optional[Union[str, BaseScorer]] = None,
    model_dir: Optional[str] = None,
    preset: Optional[str] = None,
    aggregate: str = 'mean',
    **kwargs
) -> float
```

Score a single peptide (higher = more foreign) using a ModelManager model name or scorer instance (`model_dir` for custom directory, `preset` for scorer construction, `aggregate` for k-mer aggregation, `**kwargs` forwarded to `create_scorer()`).

```python
from weirdo import load_model, score_peptide
scorer = load_model('my-mlp')
score = score_peptide('MTMDKSEL', model=scorer)
```

### `weirdo.score_peptides`

```python
def score_peptides(
    peptides: Sequence[str],
    model: Optional[Union[str, BaseScorer]] = None,
    model_dir: Optional[str] = None,
    preset: Optional[str] = None,
    aggregate: str = 'mean',
    **kwargs
) -> np.ndarray
```

Batch version of `score_peptide` with the same options; returns an array of foreignness scores.

### `weirdo.create_scorer`

```python
def create_scorer(
    preset: str = 'default',
    cache: bool = True,
    auto_download: bool = False,
    train_data: Optional[Sequence[str]] = None,
    train_labels: Optional[Any] = None,
    target_categories: Optional[List[str]] = None,
    **overrides
) -> BaseScorer
```

Build a scorer from a preset (`'default'`, `'fast'`), optionally caching, auto-downloading reference data, training on `train_data`/`train_labels`/`target_categories`, or overriding config fields via `**overrides` (trainable scorers remain untrained unless training data is supplied).

## Model Artifacts

### `weirdo.list_models`

- `list_models(model_dir=None)` → locally installed trained models

### `weirdo.load_model`

- `load_model(name, model_dir=None)` → load local model by name

### `weirdo.save_model`

- `save_model(scorer, name, model_dir=None, overwrite=False)` → save trained model

### `weirdo.list_pretrained_models`

- `list_pretrained_models(model_dir=None)` → built-in downloadable model descriptors

### `weirdo.download_pretrained_model`

- `download_pretrained_model(name, model_dir=None, overwrite=False)` → download/install a built-in pretrained model

### `weirdo.download_model_from_url`

- `download_model_from_url(name, url, model_dir=None, overwrite=False, expected_sha256=None)` → download/install model archive from URL

## Scorer Classes

### `weirdo.scorers.MLPScorer`

```python
class MLPScorer(TrainableScorer):
    def __init__(
        self,
        k: int = 8,
        hidden_layer_sizes: Tuple[int, ...] = (256, 128, 64),
        activation: str = 'relu',
        alpha: float = 0.0001,
        learning_rate_init: float = 0.001,
        max_iter: int = 200,
        early_stopping: bool = True,
        use_dipeptides: bool = True,
        batch_size: int = 256,
        random_state: Optional[int] = None,
        loss: str = 'auto',
        positional: bool = False,
        whole_peptide: bool = False
    )
```

Parametric MLP scorer (one BCE sigmoid output per binary label with `loss='auto'`; set `whole_peptide=True` to featurize complete peptides without `k`-mer windowing):

- `train(peptides, labels, target_categories=None, val_peptides=None, val_labels=None, cache_features=False, restore_best=True, ...)`
- `score(peptides, aggregate='mean', combine='max')` → scores in `[0, 1]`
- `predict_proba(peptides, aggregate='mean')` → category probabilities
- `foreignness(peptides, aggregate='mean', combine='max')` → pathogen-vs-self foreignness
- `predict_dataframe(peptides, aggregate='mean', combine='max')` → full DataFrame

### `weirdo.scorers.SwissProtReference`

```python
class SwissProtReference(StreamingReference):
    def __init__(
        self,
        categories: Optional[List[str]] = None,
        k: int = 8,
        data_path: Optional[str] = None,
        lazy: bool = False,
        use_set: bool = False,
        auto_download: bool = False
    )
```

SwissProt k-mer reference: `load()`, `contains(kmer)`, `get_frequency(kmer, default=0.0)` (`1.0` if present), `get_categories()`, `get_kmer_categories(kmer)`, `iter_kmers()`.

## Configuration

### `weirdo.scorers.ScorerConfig`

```python
@dataclass
class ScorerConfig:
    scorer: str = 'mlp'
    reference: str = 'swissprot'
    k: int = 8
    scorer_params: Dict[str, Any] = field(default_factory=dict)
    reference_params: Dict[str, Any] = field(default_factory=dict)
    training_params: Dict[str, Any] = field(default_factory=dict)
```

- Class methods: `from_preset(name)`, `from_dict(data)`, `from_yaml(path)`, `from_json(path)`
- Methods: `build(auto_load=True, train_data=None, train_labels=None, target_categories=None, **train_overrides)`, `to_dict()`

## Registry

### `weirdo.scorers.register_scorer`

```python
@register_scorer('name', description='...')
class MyScorer(BaseScorer):
    ...
```

### `weirdo.scorers.register_reference`

```python
@register_reference('name', description='...')
class MyReference(BaseReference):
    ...
```

### Other Registry Functions

- `list_scorers()`, `list_references()`, `create_scorer(name, **params)`, `create_reference(name, **params)`

## Base Classes

### `weirdo.scorers.BaseScorer`

- Implement: `fit(reference)`, `score(peptides)`
- Provided: `fit_score(reference, peptides)`, `get_params(deep=True)`, `set_params(**params)`, `is_fitted`

### `weirdo.scorers.BaseReference`

- Implement: `load()`, `contains(kmer)`, `get_frequency(kmer, default)`, `get_categories()`, `iter_kmers()`

## Amino Acid Data

### Alphabets

```python
from weirdo import (
    canonical_amino_acids,        # List[AminoAcid]
    canonical_amino_acid_letters, # List[str]
    extended_amino_acids,         # List[AminoAcid]
    extended_amino_acid_letters,  # List[str]
    amino_acid_letter_indices,    # Dict[str, int]
)
```

### Properties

```python
from weirdo.amino_acid_properties import (
    hydropathy, volume, polarity, mass, ...
)
```

### Matrices

```python
from weirdo.blosum import blosum62_dict, blosum62_matrix
from weirdo.pmbec import pmbec_dict, pmbec_matrix
```

### Vectorization

```python
from weirdo import PeptideVectorizer

vectorizer = PeptideVectorizer(max_ngram=2, normalize_row=True)
X = vectorizer.fit_transform(sequences)
```

## Data Management

### `weirdo.DataManager`

```python
class DataManager:
    def __init__(
        self,
        data_dir: Optional[Path] = None,
        auto_download: bool = False,
        verbose: bool = True,
        uniprot_url: Optional[str] = None
    )
```

Manages SwissProt reference datasets (`'swissprot-sequences'` fetched via `datacache` from UniProt divisions; `'swissprot-8mers'` built from it; `uniprot_url` / `WEIRDO_UNIPROT_URL` selects a mirror).

- Methods: `download(name, force=False)`, `download_all()`, `is_downloaded(name)`, `get_data_path(name)`, `delete_download(name)`, `delete_all_downloads()`, `status()`, `print_status()`, `clear_all()`

```python
from weirdo import DataManager

dm = DataManager()
dm.download('swissprot-8mers')
dm.print_status()
dm.clear_all()
```

### `weirdo.get_data_manager`

```python
def get_data_manager(
    data_dir: Optional[Path] = None,
    auto_download: bool = False,
    verbose: bool = True
) -> DataManager
```

Returns the default `DataManager` singleton.

### `weirdo.ensure_data_available`

```python
def ensure_data_available(auto_download: bool = False) -> Path
```

Ensures reference data exists, optionally downloading it.

### `weirdo.pmhc_weirdo_score`

```python
pmhc_weirdo_score(peptides, mhcflurry_presentation_scores, netmhcpan_ba_ranks,
                  weirdo_weight=0.1, weirdo_scores=None, face_weight=0.1) -> pandas.DataFrame
```

Frozen rank-normalised combination of MHCflurry presentation and NetMHCpan BA rank, plus `weirdo_weight` × centred rank of the packaged ensemble's `virus_foreign_like` head (`weirdo_weight=0` needs no torch) and `face_weight` × centred rank of self-relative TCR-face surprise. Measured gain over the pMHC core is small; see the 2.5.0 changelog entry.

### `weirdo.evaluation_cohorts`

`EVALUATION_COHORTS` and `cohort_status(root, with_checksums=False)` describe the T-cell evaluation datasets; see [Evaluation data sources](data-sources.md).

## UniProt Data and K-mer Tables

### `weirdo.uniprot`

- `fetch_swissprot_divisions(download_dir, divisions=None, release=None, base_url=None, force=False, show_progress=False, timeout=60)` → `DownloadedRelease(version, base_url, paths, files)` (verifies UniProt sizes/MD5s via `datacache` into `download_dir/release-<version>/`; falls back to newest complete cached release offline)
- `fetch_release(base_url=None)` → `UniProtRelease(version, files)` (`RELEASE.metalink`)
- `iter_swissprot_sequences(path)` → `(entry_name, sequence)` from `.dat`/`.dat.gz`
- `build_sequence_table(division_paths, output_path)` → writes `identifier,sequence,category` rows, returns count
- `read_sequence_table(path_or_dataframe)` → DataFrame (supports legacy index-column layout)
- Constants: `SWISSPROT_DIVISIONS`, `UNIPROT_BASE_URL`

### `weirdo.kmer_table`

- `build_kmer_table(sequences, output_path, k=8, categories=None, memory_passes=4)` → writes sorted canonical-20 k-mer table (`seq`, boolean category columns, `label_count`) using ~`1/memory_passes` memory, returns k-mer count
- `iter_kmer_masks(sequences, bits, k=8)` → streamed sorted packed k-mers with category bitmasks
- Primitives (5 bits/residue, `k <= 12`): `encode_residues`, `window_codes`, `unique_with_masks`, `decode_kmers`, `masks_to_matrix`

### `weirdo.scorers.peptide_features`

- `extract_features(peptide, k=8, use_dipeptides=True, positional=False)` / `extract_features_batch(peptides, ...)`
- `get_feature_names(use_dipeptides=True, positional=False, k=8)`, `feature_count(...)`

## Command-Line Interface

```bash
# Setup
weirdo setup                  # Download SwissProt from UniProt and build the reference data

# Data management
weirdo data list              # List datasets (alias: ls, status)
weirdo data download          # Build swissprot-8mers from UniProt (or: data download swissprot-sequences)
weirdo data clear             # Clear data
weirdo data path              # Show data directory
weirdo data cohorts           # T-cell evaluation datasets: sources, builders, local status (--checksums)

# Model training + scoring
weirdo models train --data train.csv --name my-model
weirdo score PEPTIDE...                       # bundled swissprot-categories model
weirdo score --model my-model PEPTIDE...      # a trained model; --combine max|sum, --csv
weirdo models available                       # bundled and downloadable models
```
