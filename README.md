# Deep Reinforcement Learning versus Local Search for Joint Edge-Server and AI Model Placement under Equal Simulation Budgets

Python code of the paper by Muhammad Adnan, Khalil Ullah, Mohammed A. Bou-Rabee, Muhammad Ismail Mohmand and Abdallah Namoun.

The code compares a learned method (JointPlace-PPO) with local search (joint simulated annealing, GA + SA, GA) for choosing edge-server sites and the AI models that each server holds. Every method gets the same number of simulator evaluations.

This repository contains code and settings only. The datasets must be downloaded from their original sources (see [Datasets](#datasets)). Results are not included; the programs below create them.

## Contents

| Path | Content |
|---|---|
| `smoke_test.py` | Quick test on synthetic data |
| `code_v3/env.py` | Simulator and workload model |
| `code_v3/data.py` | Loaders for Shanghai Telecom, Milan and EUA |
| `code_v3/drl.py` | JointPlace-PPO |
| `code_v3/search.py`, `baselines.py` | Test-time search, joint SA, GA, GA + SA and other baselines |
| `code_v3/run_v3.py`, `run_parallel.py` | Experiments of the paper and the parallel launcher |
| `code_v3/report_v3.py` | Script that made the tables and figures of the paper (see [Notes](#notes)) |
| `code_v3/tests_v3.py` | Tests of the simulator (needs the Shanghai data) |
| `code_v3/run_v2.py`, `report_v2.py`, `tests_equivalence.py` | Earlier version, kept because it belongs to the frozen code |
| `paper/results_v3/` | Frozen settings of the paper and SHA-256 hashes of the frozen code. Results are written here |
| `revision1/code/run_revision1.py` | Additional experiments of the revision |
| `revision1/code/fastsim.py`, `ckpt.py`, `rev1_lib.py` | Compiled simulator, checkpoints, discrete-event simulation and tuning space |
| `revision1/code/` (other files) | Unchanged copies of the files in `code_v3/` |
| `revision1/config/` | Settings of the revision experiments |
| `revision1/prepare_data.py` | Builds the input files of the revision experiments from the downloaded data |

## Installation

Python 3.11 was used for the paper. No GPU is needed.

**Windows (PowerShell)**

```powershell
git clone <address of this repository> edge-placement
cd edge-placement
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. Use a folder with a short path: the installation can fail if the path is very long.

**Linux**

```bash
git clone <address of this repository> edge-placement
cd edge-placement
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Google Colab** (one cell; start every later command with `!`)

```
!git clone <address of this repository> edge-placement
%cd edge-placement
!pip install -r requirements.txt
```

Colab deletes its files when a session ends. For long runs, mount Google Drive and keep the results there. `run_revision1.py` does this if the environment variable `REV1_OUT` is set, for example `%env REV1_OUT=/content/drive/MyDrive/revision1-results`.

## Quick test without any dataset

```
python smoke_test.py
```

This runs both experiment programs on small synthetic data with very short settings. It only shows that the code runs; the numbers have no meaning. It ends with `SMOKE TEST PASSED` after about @@ minutes. The output folders `paper/smoke_v3/` and `revision1/results/smoke/` can be deleted afterwards.

## Datasets

Create the folders below in the main folder and keep the original file names. The loaders write cache files to `data/<name>/_cache/` on first use.

| Dataset | Folder | Files | Download |
|---|---|---|---|
| Shanghai Telecom | `data/shanghai/` | The twelve half-month `.xlsx` files, June to November 2014 | https://wangshangguang.github.io/telecom_dataset/ ("Download for 6 months") |
| Milan (Telecom Italia) | `data/milan/` | `sms-call-internet-mi-2013-11-04.txt` to `sms-call-internet-mi-2013-11-24.txt` (21 files, about 7.4 GB) | https://doi.org/10.7910/DVN/EGZHFV |
| | `data/milan/` | `milano-grid.geojson` | https://doi.org/10.7910/DVN/QJWLFU |
| EUA | `data/eua/` | `site-optus-melbCBD.csv` (folder `edge-servers`) and `users-melbcbd-generated.csv` (folder `users`) | https://github.com/swinedge/eua-dataset |

Please follow the terms of the data owners. The Shanghai Telecom data are for educational and non-commercial use, may not be redistributed, and require citation of the papers listed on the download page. The Milan data are published under the Open Database License (ODbL).

## Experiments of the paper

```
cd code_v3
python tests_v3.py
python run_v3.py --list
python run_v3.py --job main_shanghaib_0_core
python run_v3.py --launch --workers 4
```

`--list` shows the 140 jobs, `--job` runs one of them, and `--launch` runs all that are not finished. The complete run took about 375 job-hours on a laptop with four processor threads. Results are written to `paper/results_v3/jobs/`, one file per job.

## Experiments of the revision

```
cd revision1
python prepare_data.py
python code/run_revision1.py --test
python code/run_revision1.py --launch
python code/run_revision1.py --status
```

* `prepare_data.py` needs the Shanghai and Milan data. It also collects the trained policies of the jobs `main_shanghaib_0_core` to `main_shanghaib_9_core` and `main_milan_0_core` to `main_milan_9_core` of the paper. Without them, only the jobs `xfer_*` and `abl_*_ref` cannot run. Run it again when these jobs are finished, before the first `--launch`.
* `--test` compares the compiled simulator and the resumable loops with the original code.
* `--launch` can be stopped at any time. It continues from the last checkpoint when it is started again.
* Do not edit files in `revision1/` between two launches. The program compares them with `MANIFEST.sha256` and stops if they changed.

## Notes

* Simulation counts and costs are reproducible for a given seed and software version. Wall times depend on the computer.
* `report_v3.py` was written for the stored outputs and the run log of the original run, which are not part of this repository. It does not work on the output of a new run without changes.
* `tests_equivalence.py` belongs to an earlier version and does not run on its own. `tests_v3.py` uses one of its functions.

## Citation

> Adnan, M.; Ullah, K.; Bou-Rabee, M.A.; Mohmand, M.I.; Namoun, A. Deep Reinforcement Learning versus Local Search for Joint Edge-Server and AI Model Placement under Equal Simulation Budgets. Manuscript under review, 2026.

## License

The code is released under the [MIT License](LICENSE). The datasets have their own terms.
