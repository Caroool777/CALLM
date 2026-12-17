import os
def prepare_initial(seed):
    import random
    import pandas as pd
    from callm.common import ROOT, BASE, read_json, sha
    from callm.official_oracle import canonicalize
    dataset = ROOT / 'data/zinc250k.csv'
    provenance = read_json(ROOT / 'data/provenance.json')
    if sha(dataset) != provenance['sha256']:
        raise RuntimeError('ZINC data hash differs from the supplied dataset')
    bundled = pd.read_csv(ROOT / 'data/initial_populations.csv')
    selected = bundled[bundled.seed == seed].sort_values('position')
    if len(selected) == 120:
        initial = selected.canonical_smiles.tolist()
    else:
        unique = []
        seen = set()
        for text in pd.read_csv(dataset).smiles:
            key, _, _ = canonicalize(text.strip())
            if key and key not in seen:
                seen.add(key)
                unique.append(key)
        initial = random.Random(seed).sample(unique, 120)
    if len(initial) != 120 or len(set(initial)) != 120:
        raise RuntimeError('Initialization requires 120 distinct valid molecules')
    path = BASE / 'initial_populations' / f'seed_{seed}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if pd.read_csv(path).canonical_smiles.tolist() != initial:
            raise RuntimeError('Cached initial population differs from the bundled protocol')
    else:
        temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
        pd.DataFrame({'canonical_smiles': initial}).to_csv(temporary, index=False)
        temporary.replace(path)
