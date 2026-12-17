# Data and upstream components

- **PMO**. Gao et al., *Sample Efficiency Matters: A Benchmark for Practical Molecular Optimization*, NeurIPS 2022. Protocol and reference implementation at https://github.com/wenhao-gao/mol_opt and https://arxiv.org/abs/2206.12411. The reference examined for this extraction was commit `2da631be85af8d10a2bb43f2de76a03171166190`.
- **ZINC-250K**. The included CSV is the original project input, with its source SHA256 retained. The corresponding PMO ZINC SMILES source is https://github.com/wenhao-gao/mol_opt/blob/2da631be85af8d10a2bb43f2de76a03171166190/main/mars/data/zinc.txt. See https://zinc.docking.org/ for the upstream ZINC database.
- **Therapeutics Data Commons**. PyTDC 0.4.17 provides task oracle interfaces. Source and oracle assets are maintained at https://github.com/mims-harvard/TDC. Cite TDC in addition to the original benchmark when reporting results.
- **BioT5**. The frozen model and tokenizer are downloaded from https://huggingface.co/QizhiPei/biot5-base-text2mol at the revision recorded in `data/model.json`. Please retain the model's upstream usage terms and attribution.
- **Graph operators**. The graph crossover and mutation routines retain the existing CALLM project's RDKit implementation. Comments and upstream references present in those source files are preserved.

- **LRRK2 QSAR**. The supplied LightGBM scorer, fitted model and reference fingerprints are required input assets for LRRK2 optimization. The accompanying training dataset retains its activity labels.

Upstream packages, models and datasets retain their respective terms. This distribution does not assign a new license to third-party materials. The CALLM authors should specify their preferred license for their own code when publishing the repository.
