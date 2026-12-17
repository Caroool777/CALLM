"""Export the observed search trajectory and PMO metrics after a completed budget."""
import pandas as pd
from .common import atomic_json, check_model
from .metrics import independent_metrics


def export_run(engine):
    directory = engine.directory
    rows = engine.ledger.rows
    budget = engine.config['max_oracle_calls']
    if len(rows) != budget:
        raise RuntimeError('Search has not completed the requested oracle budget')
    metrics = independent_metrics(rows, budget)
    curves = metrics.pop('curves')
    pd.DataFrame(rows).to_csv(directory / 'evaluations.csv', index=False)
    proposals = pd.concat(
        [pd.read_parquet(path) for path in sorted((directory / 'chunks').glob('*_proposals.parquet'))],
        ignore_index=True,
    ).sort_values('proposal_index')
    proposals.to_parquet(directory / 'proposals.parquet', index=False)
    pd.DataFrame(engine.generations).to_csv(directory / 'generation_log.csv', index=False)
    trajectory = []
    previous = {k: 0.0 for k in (1, 10, 100)}
    area = {k: 0.0 for k in previous}
    last = 0
    for count, tops in sorted(curves.items()):
        row = {'oracle_calls': count}
        for k in previous:
            area[k] += (count - last) * (previous[k] + tops[k]) / 2
            row[f'top{k}'] = tops[k]
            row[f'running_auc_top{k}'] = area[k] / count if count else 0.0
            previous[k] = tops[k]
        trajectory.append(row)
        last = count
    pd.DataFrame(trajectory).to_csv(directory / 'trajectory.csv', index=False)
    top = sorted(rows, key=lambda row: (-row['official_score'], row['oracle_index']))[:100]
    pd.DataFrame(top).to_csv(directory / 'top100_molecules.csv', index=False)
    check_model(engine.config['biot5_model_name'])
    if engine.llm_editor.model.training or any(p.requires_grad for p in engine.llm_editor.model.parameters()):
        raise RuntimeError('BioT5 parameters must remain frozen')
    metrics.update(
        status='COMPLETE', task=engine.config['task'], seed=engine.config['seed'],
        max_oracle_calls=budget, unique_oracle_calls=len(rows),
        physical_oracle_calls=engine.ledger.attempts, oracle_failure_count=engine.ledger.failures,
        initialization_calls=sum(row['is_initial'] for row in rows),
        offspring_calls=sum(not row['is_initial'] for row in rows),
        runtime_seconds=engine.elapsed, gpu_inference_seconds=engine.llm_editor.gpu_seconds,
        oracle_evaluation_seconds=engine.ledger.seconds,
        termination_reason='unique_oracle_budget_reached',
        model_weights_unchanged=True,
    )
    atomic_json(directory / 'metrics.json', metrics)
