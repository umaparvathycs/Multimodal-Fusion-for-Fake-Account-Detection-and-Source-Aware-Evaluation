# Twitter Bot Detection: Research Code and Reproducibility

This repository contains the source code for experiments on Twitter/X bot-account detection using profile information and related machine-learning methods.

**Important:** The datasets are not included in this repository. Users must obtain them from their respective sources and place the files in the local directory structure described below. Do not commit the downloaded datasets, raw account records, trained model files, or large generated outputs.

---

## 1. Repository contents

| File | Purpose |
|---|---|
| `bot_pipeline_full_1.py` | Main experimental pipeline |
| `bot_io.py` | Shared dataset readers, profile standardisation, label handling and feature preparation |
| `evaluvation.py` | Supplementary evaluation experiments |
| `log transformation.py` | Supplementary log-transformation experiments |
| `make_figures.py` | Generates figures from previously generated experiment outputs |
| `train_final_detector.py` | Trains and applies the profile-based XGBoost detector |
| `merge.py` | Data-merging utility; use only after checking/fixing the known `append` indexing issue |
| `requirements.txt` | Core Python dependencies |
| `requirements-optional.txt` | Optional dependencies for experiments that require them |
| `.gitignore` | Prevents local datasets, model artefacts and generated outputs from being committed |

The helper module `bot_io.py` must remain in the same project directory as scripts that import it.

## 2. Datasets and access

### 2.1 Cresci-style Twitter bot datasets

The main Cresci-style pipeline expects these eight CSV files directly inside the local `data/` directory:

```text
data/
├── genuine.csv
├── social_spambots_1.csv
├── social_spambots_2.csv
├── social_spambots_3.csv
├── traditional_spambots_1.csv
├── traditional_spambots_2.csv
├── traditional_spambots_4.csv
└── fake_followers.csv
```

Dataset references supplied for this project:

1. [Identify-Fake-Accounts-in-Twitter — Dataset directory](https://github.com/tongkewu/Identify-Fake-Accounts-in-Twitter-/tree/master/Dataset)
2. [Twitter Fake Account Dataset](https://github.com/Bharti-Goyal/Twitter-Fake-account-dataset)

Check the source repository's own documentation and terms before downloading or redistributing data. These links may refer to overlapping copies or mirrors; do not count them as two independent datasets without checking their provenance.

After obtaining the files, extract/copy the eight CSVs into `data/` using the exact filenames above. The scripts do not expect the ZIP archive itself in place of the extracted CSV files.

### 2.2 TwiBot-20

Official project repository: [BunsenFeng/TwiBot-20](https://github.com/BunsenFeng/TwiBot-20)

The official repository describes `train.json`, `dev.json`, `test.json`, and `support.json` as the training, validation, test and support partitions. It states that the full dataset is not directly posted because of privacy issues and that researchers should contact the maintainers for research access. Follow the maintainers' access conditions.

The project files examined for this codebase had the following partition sizes:

| File | Records | Bot label (`1`) | Human label (`0`) |
|---|---:|---:|---:|
| `train.json` | 8,278 | 4,646 | 3,632 |
| `dev.json` | 2,365 | 1,303 | 1,062 |
| `test.json` | 1,183 | 640 | 543 |
| **Total** | **11,826** | **6,589** | **5,237** |

In these files, label `1` denotes a bot and label `0` denotes a human. Preserve the original partitions:

- Use `train.json` for model fitting.
- Use `dev.json` for validation/model selection.
- Keep `test.json` untouched until final evaluation.

The local file `twibot20_labeled.json` is a **profile-only consolidated derivative** of the three labelled partitions. In the supplied copy, its IDs and labels matched the combined train/dev/test records. It is not an additional independent split and must not be counted as extra observations.

Suggested local-only layout:

```text
data/
└── twibot20/
    ├── train.json
    ├── dev.json
    ├── test.json
    └── twibot20_labeled.json
```

The current `train_final_detector.py` external-data option appends an external labelled dataset to Cresci and then performs a random split of the combined table. **That procedure is not an independent TwiBot-20 test.** Do not report it as cross-dataset generalisation. A valid cross-dataset experiment should train/tune without using the held-out TwiBot-20 test records and evaluate on that untouched test partition using a dedicated evaluation procedure.

The profile detector uses profile biography and account metadata features. It does not use the full tweet histories or neighbour graph as model inputs.

## 3. Local project structure

A recommended layout is:

```text
project/
├── bot_pipeline_full_1.py
├── bot_io.py
├── evaluvation.py
├── log transformation.py
├── make_figures.py
├── train_final_detector.py
├── merge.py
├── requirements.txt
├── requirements-optional.txt
├── README.md
├── .gitignore
├── data/                         # local only; do not upload datasets
│   ├── genuine.csv
│   ├── social_spambots_1.csv
│   ├── social_spambots_2.csv
│   ├── social_spambots_3.csv
│   ├── traditional_spambots_1.csv
│   ├── traditional_spambots_2.csv
│   ├── traditional_spambots_4.csv
│   └── fake_followers.csv
├── outputs/                      # generated locally; do not commit
├── figures/                      # generated locally; commit only selected final figures if appropriate
└── models/                       # trained models; do not commit large model files
```

The `data/` directory can be created in a fresh clone. The `.gitkeep` file only preserves the empty directory; it is not a dataset.

## 4. Environment setup

Recommended: Python 3.10 or 3.11 in a clean virtual environment.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux/macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For optional experiments, install:

```bash
pip install -r requirements-optional.txt
```

If installation fails, check the Python version and the package's supported Python/platform versions. GPU-enabled frameworks may require a separate installation matching the local CUDA/driver environment.

## 5. Running the code

Run commands from the project root, where the `.py` files are located.

### 5.1 Main experimental pipeline

The main script has been used with the `all` stage:

```bash
python bot_pipeline_full_1.py --stage all
```

Check the script's available arguments before running a different stage:

```bash
python bot_pipeline_full_1.py --help
```

Ensure the expected dataset files are extracted into the required local data directory before starting. The precise output files and intermediate artefacts depend on the selected pipeline stages and script configuration.

### 5.2 Final profile-based detector

Train using the eight Cresci CSV files:

```bash
python train_final_detector.py train --data_dir ./data --features meta+bio --out detector.joblib
```

Alternative metadata-only feature set:

```bash
python train_final_detector.py train --data_dir ./data --features meta --out detector_meta.joblib
```

Optional threshold selection for a target human false-positive rate (for example, 1%):

```bash
python train_final_detector.py train --data_dir ./data --features meta+bio --fpr 0.01 --out detector_fpr01.joblib
```

Score a CSV/JSON/JSONL file containing compatible profile fields:

```bash
python train_final_detector.py predict --model detector.joblib --input profiles.csv --output scored.csv
```

The prediction output includes a bot probability, a threshold-based predicted label and the strongest feature contributions reported by the model. Treat predictions as triage signals for human review, not as proof that an account is automated.

**Evaluation caveat:** The script reports a random held-out split from the data supplied to its training command. If an external dataset is added through its environment-variable interface, it is mixed into the same table before the random split. This does not constitute an independent external test. Avoid presenting those results as a clean cross-dataset benchmark.

### 5.3 Supplementary evaluation

The supplementary script supports selecting experiments. For the attention/log experiment:

```bash
python evaluvation.py --exps attnlog
```

Inspect the script's help and configuration for other available experiment names and any external data paths:

```bash
python evaluvation.py --help
```

Some experiments may require additional datasets or optional dependencies. Do not assume they can run from the Cresci files alone.

### 5.4 Figure generation

Figures are generated from experiment outputs, so run the corresponding experiment first:

```bash
python make_figures.py
```

If the expected result files are missing, figure generation cannot be reproduced from a fresh clone until the relevant experiment outputs have been created. Generated result files are not included with the repository unless explicitly documented.

### 5.5 Log-transformation experiment

The script filename contains a space:

```bash
python "log transformation.py"
```

Review the script's input paths and configuration before running it. It may execute its experiment at import/run time.

### 5.6 Merge utility

`merge.py` is not listed as a standard pipeline step. Before using it, verify the current version and correct the known `users.append[...]` issue if it is still present. Do not rely on it until a small test confirms that the merged output is correct.

## 6. Feature description of the final profile detector

The detector is based on profile information rather than tweet text or the follower/following graph.

Metadata features include:

- Status/tweet count
- Followers count
- Friends/following count
- Favourites count
- Listed count
- Reputation ratio

With `--features meta+bio`, additional simple biography features are included, such as biography length, word count, empty-bio indicator, URL/hashtag/mention/digit counts and non-ASCII character fraction.

Missing numeric values are handled using median imputation fitted on the training data.

## 7. Reproducibility and responsible reporting

For a reproducible experiment, record:

- Dataset source, access date/version and any preprocessing applied.
- Exact train/validation/test partition used.
- Random seeds and model parameters.
- Python and package versions.
- Whether results are random-split, source-wise, temporal or independent cross-dataset results.
- All excluded records and missing-feature handling.
- The exact command and configuration used to generate each table or figure.

Do not combine original train/dev/test partitions and then randomly split the combined records when claiming benchmark test performance. Keep the original test set isolated.

Twitter/X account classification is uncertain and subject to dataset age, sampling bias, platform changes and concept drift. Model outputs should support further review rather than automatic enforcement.

## 8. What is intentionally not stored in GitHub

Do not upload:

- `train.json`, `dev.json`, `test.json`, `support.json` or `twibot20_labeled.json`
- Cresci CSV files or `data.zip`
- Raw user/tweet/profile records
- Virtual environments (`.venv/`)
- Trained model files (`.joblib`, `.pkl`, `.pt`, `.h5`, etc.)
- Large generated result files, caches or temporary files

The repository documents dataset access and expected filenames instead.

## 9. Citation and acknowledgement

If you use TwiBot-20, cite its associated paper:

```bibtex
@inproceedings{feng2021twibot20,
  title={TwiBot-20: A Comprehensive Twitter Bot Detection Benchmark},
  author={Feng, Shangbin and Wan, Herun and Wang, Ningnan and Li, Jundong and Luo, Minnan},
  booktitle={Proceedings of the 30th ACM International Conference on Information and Knowledge Management},
  year={2021}
}
```

For the Cresci datasets, consult the source repositories and the original dataset publication(s) for the appropriate citation and usage conditions. Retain dataset attribution in any publication or derivative work.

## 10. Status and limitations

This repository is intended to share research code and document the data preparation needed to reproduce the experiments. Not every script has been verified to run from a clean environment with every optional dataset installed. In particular:

- The main pipeline requires the expected extracted Cresci CSV files.
- Figure generation requires the corresponding experiment outputs.
- Some supplementary experiments may require optional packages or external data.
- The final detector's random-split evaluation should not be confused with independent cross-dataset evaluation.
- `merge.py` should be checked/fixed before use.

Please report reproducibility issues with the command, Python version, package versions and full error message.
