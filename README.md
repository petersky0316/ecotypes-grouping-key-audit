# Grouping-key integrity audit of a public plant-phenotyping release

Reproduction package for the manuscript *"Identity-aware validation of machine learning for temporal
plant phenotyping: a reproducible grouping-key audit"*.

Repository: <https://github.com/petersky0316/ecotypes-grouping-key-audit>

Everything here runs from files already published by someone else: the audited deposit and the
ChronoRoot archive. No data were generated and no unpublished input is required. The package contains
derived audit outputs and synthetic observations only; it does not redistribute the third-party source
images or feature tables.

## What is audited

* **Primary target** — the code-and-data deposit of Sarić et al. (2025), *Computer vision-based
  recognition and distinction of Arabidopsis thaliana ecotypes using supervised deep learning models*,
  The Plant Phenome Journal 8(1):e70041, doi:10.1002/ppj2.70041
  (`Computer_based_Recognition_of_Arabidopsis_thaliana_Ecotypes`). The audit reads the two released
  feature tables (35,021 raw-table rows + 22,542 cropped-table rows = 57,563 rows) and the two
  released split-configuration files.
* **External replication** — ChronoRoot 2.0, GigaDB doi:10.5524/102804 (911 single-channel infrared
  frames, a different modality, task and publisher).

## Inputs

Fetch the two upstream releases, then point the two environment variables at local copies; both
default to a `data/` directory next to this README.

```
git clone https://github.com/pisyntor/Computer_based_Recognition_of_Arabidopsis_thaliana_Ecotypes
# ChronoRoot 2.0 supporting data: https://doi.org/10.5524/102804

export ECOTYPES_REPO=/path/to/Computer_based_Recognition_of_Arabidopsis_thaliana_Ecotypes
export CHRONOROOT_DIR=/path/to/chronoroot2          # contains ArabidopsisDataset.zip, TomatoDataset.zip
```

Files consumed, relative to `ECOTYPES_REPO`:

| path | used for |
|---|---|
| `code/02_data_complexity/01_extracted_features/internal_datasets/all_features_truncated.csv` | raw feature table |
| `code/02_data_complexity/01_extracted_features/internal_datasets/all_features_cropped_truncated.csv` | cropped feature table |
| `code/04_modelling/01_data_split_configs/NEW25split.json`, `NEW8split.json` | released split configurations |
| `data/` | filesystem census of the two sub-libraries (image counts, extension census) |

A script that cannot find an input exits non-zero and prints the path it wanted; nothing falls back
to a silent skip, because a missing input would otherwise look like a null result.

## Running

```
./run_all.sh            # 15 stages, dependency order, writes out/, figs/, logs/
./run_all.sh --list     # print the stage list
./run_all.sh --from 7   # resume after stage 7
PYTHON=/path/to/python ./run_all.sh   # override interpreter discovery
./make_release.sh       # re-stage this release tree from a working directory
```

Tested with Python 3.11.18, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2,
scipy 1.17.1 and Pillow 13.0.0 (see `requirements.txt`). `run_all.sh` aborts on the first failing stage
rather than rendering a figure on a stale table, and prints the wall time of each stage. Stage 10 runs
twice — logistic regression plus random forest first, then the memorising k-nearest-neighbour arm
separately into `out/SIM_coverage_knn.csv`, which is the slower wave; both files are required by stage
14 and stage 15.

Statistics and figures can also be rebuilt from the shipped evidence alone, without the third-party
inputs:

```
python stats_finalize.py    # -> out/FINAL_*.csv
python make_figs.py         # -> figs/, and the claim ledger in its own log
```

## Outputs

| directory | contents |
|---|---|
| `out/` | 58 evidence tables (CSV), one per audit block |
| `figs/` | 10 figures as PDF + PNG, and `figs/tables/` for the 6 manuscript tables plus their sub-panels, each as CSV + Markdown (11 files × 2) |
| `logs/` | the printed stdout of each stage, including the **claim ledger** in `logs/figs.log` |

The claim ledger is the reason the logs are shipped: every figure panel and table cell prints the
sentence it was drawn from, prefixed with a label (`[Fig1]`, `[Fig2 CI]`, `[Fig4 sim]`, …), so a quoted
number in the manuscript can be matched against a printed line rather than trusted.

## Where the headline numbers live

| claim | file | notes |
|---|---|---|
| image-minus-plant paired macro-F1 difference, per seed | `out/EXP_paired_ci.csv` | 30 cells; class-stratified plant-cluster bootstrap, 2,000 draws |
| legacy row-only version of that contrast | `out/EXP_paired_ci_row_disjoint.csv` | sensitivity record, **not** filename-disjoint |
| released-key equivalence (TOST, ±2 points) | `out/EXP_equivalence.csv` | 8 cells, 6 equivalent |
| every partition score behind those cells | `out/EXP_equivalence_partitions.csv` | 12 groupings × 20 randomized partitions |
| strict removal controls | `out/EXP_drift_class_size_control.csv` | 200 draws per learner, 141 train / 11 test plants, 6 classes |
| legacy removal controls | `out/EXP_drift_control.csv` | matched before class restriction only; not size-controlled inference |
| split exposure under key errors | `out/SIM_keyintegrity_groups.csv` | any-fold mean **and** worst single-fold maxima, reported separately |
| corrected conditional coverage | `out/SIM_coverage.csv`, `out/SIM_coverage_knn.csv` | 1 plant/class is degenerate: zero width, zero coverage |
| declared families and Holm adjustment | `out/FINAL_multiplicity.csv` | two families: 8 equivalence cells, 2 control cells |
| external acquisition-unit sharing | `out/EXT_chronoroot_census.csv` | filename+size matching, no Dice measurement |

## Revisions after the first full pipeline run

The 15 stages ran end to end once under the earlier code state. Four analyses were then corrected and
each corrected stage was rerun on its own; those transcripts are the `logs/eaai_*.log` files, which
postdate `logs/run_all.out`. The complete revised pipeline has not been rerun as one uninterrupted
execution, so a fresh full run remains the strongest check a reader can perform.

1. **Paired protocol contrast.** The image-protocol training pool now excludes every released filename
   chosen for the frame holdout, including that filename's copies in the other sub-library. Disjointness
   is defined by the released filename, not an image-content hash. Both training counts, the
   excluded-copy counts and the zero filename-overlap assertions are recorded per seed. Enforcing
   filename separation changes the measured contrast: the cropped-table random-forest difference moved
   from 35.2 to 31.4 percentage points.
2. **Removal controls.** Random controls now match plant counts within each class and library *after*
   the class restriction, giving exactly 141 training and 11 test plants for both learners. The older
   controls, which matched counts before the restriction and therefore not at the evaluated split, are
   retained as labelled sensitivity records only.
3. **Split exposure.** Two estimands are reported instead of one: the mean number of specimens appearing
   in more than one of the five assigned folds, and the independently calculated worst single-fold plant
   and row maxima. Plant and row maxima are computed separately and are not the same specimen set. The
   structural columns of the earlier census are unchanged, bit for bit.
4. **Coverage resampling.** Bootstrap draws are restricted to the plants and frames actually present in
   each sample, and plant resampling is class-stratified. At one plant per class the stratified plant
   bootstrap is degenerate; those cells are reported but excluded from the width fits.

Copy injection admits 46 model–dimension–variation–target arms at a pre-declared absolute
calibration-gap threshold of 0.10; it is a resubstitution stress test, not a dimension law. Endpoint
alignment in the manuscript's alignment table is keyed on the key-fragmentation grid, not on copy
injection.

## Reproducibility notes

* All randomness is seeded (`seed` columns in `out/EXP_*`, `SEED` constants in the simulation
  scripts); the injected-key experiments use seeds 0–2 and the measured protocol contrasts use five
  seeds.
* Confidence intervals are plant-clustered and class-stratified, reported per seed, and combined in the
  text as the envelope `[min lo, max hi]` rather than a mean of bounds. Each per-seed interval is
  conditional on that seed's fitted predictions.
* Logistic-regression coefficients are not bit-reproducible across machines by default: the solver's
  reduction order follows the BLAS thread count. Two fits with the same thread count reproduce
  byte-for-byte; fits at 1, 8 and 40 threads gave three different coefficient arrays while the
  argmax-based macro-F1 stayed identical. A reader can see this in a dozen lines, on the released
  feature table:

  ```python
  import hashlib, os
  import pandas as pd
  from sklearn.linear_model import LogisticRegression

  p = (os.environ["ECOTYPES_REPO"] + "/code/02_data_complexity/01_extracted_features/"
       "internal_datasets/all_features_cropped_truncated.csv")
  d = pd.read_csv(p)
  keep = [c for c in d.columns if c not in ("filename", "dataset", "class", "replicate")]
  co = LogisticRegression(max_iter=2000).fit(d[keep], d["class"]).coef_
  print(hashlib.sha256(co.tobytes()).hexdigest()[:16])
  ```

  Run it twice with one `OMP_NUM_THREADS` value and once with another: only the second comparison
  changes. (The features are unscaled, so scikit-learn prints a convergence warning; it is identical in
  every arm and does not affect the comparison.) `run_all.sh` therefore pins `OMP_NUM_THREADS` (override
  it explicitly to choose another value) and prints the machine's core count and the pinned value into
  `logs/run_all.out`. That transcript records 40 cores with `OMP_NUM_THREADS=8`, and its 15 stage
  timings sum to 6,594 s.
* Re-running the earlier pipeline end to end and diffing it against the tables that run replaced moved
  logistic-regression values only: 7 of 118 rows in `out/EXP_results.csv`, 7 of 118 in its partial
  counterpart, 4 of 24 in `out/EXP_protocol.csv`, 3 of 72 in `out/EXP_leakage_ladder.csv`, 3 of 8 in
  `out/EXP_equivalence.csv`, 1 of 30 in `out/EXP_paired_ci.csv` and 1 of 6 in
  `out/FINAL_sim_vs_measured.csv`. No random-forest, gradient-boosting or k-nearest-neighbour row moved.
  The largest changes were 1.1e-3 in a full-precision ladder macro-F1, 2e-3 in a TOST point estimate,
  1e-4 in a four-decimal metric column and 0.02 points in one paired interval bound — none of them at a
  precision the manuscript quotes. 48 of the 55 evidence tables present in both runs came back
  byte-identical, as did 8 of the 10 figures (the two whose pixels change are the ones drawing the moved
  logistic-regression cells), and no decision changed: every TOST verdict, Holm-adjusted p value and
  calibration-gate admission was the same in both runs. The 56th table in that comparison,
  `out/FINAL_sim_cells.csv`, is written by the current `stats_finalize.py` and postdates the earlier
  snapshot, so it had no counterpart to diff against. That diff predates the four revisions above, so it
  describes the sensitivity of the stages shared by both code states rather than of the corrected
  outputs.
* Optional knobs, all with safe defaults: `PHENO_NJOBS` (forest/boosting jobs), `PHENO_N_REPEATS`
  (random-removal controls, default 200), `PHENO_COV_MODELS` and `PHENO_COV_OUT` (which coverage wave is
  being run — stage 10 sets them for the k-nearest-neighbour wave).
* Simulation arms are admitted by a pre-declared calibration gate; a rejected arm prints its
  calibration gap to its own log and is absent from all downstream counts, so arm totals (17 rather
  than 18) can be re-derived from the logs.
* The logs shipped here were produced by `./make_release.sh`, which rewrites the working-directory
  prefix out of every printed path (outputs appear as `out/…`, `figs/…`), replaces any other absolute
  path inside the home directory with `<WORKSPACE>` or `<HOME>`, and then fails if the release tree
  still contains the home path, a generic absolute home prefix, the workspace path itself, an
  assistant-tool name or a credential-shaped string. Every file in the tree is covered, including
  this script: the patterns it greps for are assembled from bracketed character classes rather than
  written out, so the published copy contains none of them and needs no exemption from its own gate.
  A local re-run prints its own absolute paths instead.
* One internal exploration table (`SIM_matched_lowleak.csv`, a tighter 0.05 sub-threshold of the copy
  grid) is not shipped, because the declared admission rule is the 0.10 threshold and publishing a
  second un-declared subset would be ambiguous. Nothing cited depends on it.

## Licence

Apache-2.0 (see `LICENSE`), matching the licence of the audited deposit.

## What is not in this release

The manuscript, its figure-caption ledger, the reference-verification notes and the working audit tools
that parse those files (`ms_audit.py`, `refcheck.py`, `dagcheck.py`) are kept in the private working
tree, together with the local data checkouts under `data/` and the unshipped exploration table named
above. The release is the 15 stage scripts, `run_all.sh`, `make_release.sh`, `.gitignore`,
`requirements.txt`, this README, `LICENSE`, `out/`, `figs/` and the redacted `logs/`.
