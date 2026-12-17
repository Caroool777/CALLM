# CALLM

Molecular optimization with BioT5, scaffold memory, a molecule repository and graph operators.

## Installation

Use Linux and Python 3.9. A CUDA-capable GPU is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install PyTDC==0.4.17
python -m pip install -r requirements.txt
```

The pinned RDKit version is installed after PyTDC. PyTDC may report its older RDKit dependency bound. Use a CUDA-compatible build of the pinned PyTorch version.

BioT5 is fetched from `QizhiPei/biot5-base-text2mol` at revision `a924f57898bbf2d32fd27a1e6270f8775654dccb`. First use requires internet access for BioT5 and TDC assets. The LRRK2 QSAR scoring model and its applicability-domain reference fingerprints are included.



## LRRK2

Run activity optimization first, followed by lead repair:

```bash
CUDA_VISIBLE_DEVICES=0 python LRRK2/lrrk2_wt_activity_mpo.py --seed 42 --max_calls 10000 --device cuda:0
CUDA_VISIBLE_DEVICES=0 python LRRK2/lrrk2_wt_lead_repair_mpo.py --seed 42 --max_calls 10000 --device cuda:0
```

The lead-repair configuration reads the activity run's generated candidate file. Set `stage1_seed_file` in `LRRK2/config_lrrk2_wt_lead_repair_mpo.json` when using a different activity output path. `--config` accepts an override JSON file. The QSAR scorer and required assets are in `lrrk2_qsar_oracle/`.

## Data and integrity

`data/zinc250k.csv` is the ZINC input dataset; `data/provenance.json` records its source and checksum. `data/initial_populations.csv` contains ordered initialization inputs. BioT5 asset identifiers and hashes are in `data/model.json`. `MANIFEST.sha256` records the distributed files.

```bash
sha256sum -c MANIFEST.sha256
```

Upstream attribution is in `THIRD_PARTY.md`.
