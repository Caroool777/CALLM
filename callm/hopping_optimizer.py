"""Instrumented execution of the original reachable scalar CALLM Full loop.
Original selection, memory, crossover, mutation and BioT5 decoding are imported.
Only protocol bookkeeping, corrected prompts and fail-fast errors are new.
"""
import argparse,fcntl,json,os,pickle,random,sys,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem,RDLogger
from .common import *
from .selection import CulturalAlgorithmBase
from . import crossover as co
from . import mutate as mu
from .hopping_prompts import StandardBioT5
from .official_oracle import OfficialScalarOracle,canonicalize
from .ledger import Ledger


def crossover_attempt(parent_a,parent_b):
 """Reject only the confirmed RDKit reaction stereo precondition failure.

 Keep the original operator and its consumed RNG unchanged. An invalid attempt
 returns no candidate, receives no score, and is logged by prepare_generation.
 Infrastructure errors and all other exceptions must still fail the run.
 """
 try:return co.crossover(parent_a,parent_b),None
 except RuntimeError as exc:
  message=str(exc)
  if ('Pre-condition Violation' not in message or
      'Stereo Bond extremes must have less than four neighbors' not in message or
      'ReactionRunner.cpp' not in message):raise
  return None,message


def seed_everything(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.use_deterministic_algorithms(True,warn_only=True)

def rng_state():
 return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
def restore_rng(s):
 random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'])
 if s['cuda']:torch.cuda.set_rng_state_all(s['cuda'])
def survivor_selection(offspring,repository,previous,size):
 return sorted(offspring+repository,key=lambda x:x[0],reverse=True)[:size] or previous

def parquet_atomic(rows,path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.parquet')
 pd.DataFrame(rows).to_parquet(tmp,index=False);tmp.replace(path)

class StandardCALLM(CulturalAlgorithmBase):
 TASK_NAME='qed'
 def __init__(self,config,directory,source_hash,oracle=None,editor=None):
  # The base constructor creates a lazy editor; apply_config creates the original belief implementation.
  super().__init__(oracle,task_name=config['task'],max_oracle_calls=config['max_oracle_calls'],device=config['device'])
  self.apply_config(config);self.llm_editor=editor or StandardBioT5(config)
  self.config=config;self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
  (self.directory/'chunks').mkdir(exist_ok=True)
  self.source_hash=source_hash;self.config_hash=digest(config)
  self.ledger=Ledger(self.directory/'oracle_journal.jsonl',oracle or OfficialScalarOracle(config['task']),config)
  self.population=[];self.generation=0;self.phase='initialize';self.pending=None;self.generations=[];self.nodes={0:dict(active_scaffold_count=0,repository_size=0)}
  self.stale=0;self.elapsed=0.;self.batch_start_calls=0;self.proposal_offset=0;self.started=time.monotonic()
  co.configure_mol_filters(min_atom_count=6,max_atom_count=70,max_ring_size=6)
  self.llm_editor._ensure_model_loaded()
  checkpoint=self.directory/'checkpoint_latest'
  if checkpoint.exists():
   with checkpoint.open('rb') as f:s=pickle.load(f)
   if s['source_hash']!=source_hash or s['config_hash']!=self.config_hash:raise RuntimeError('Incompatible checkpoint')
   for key in ['population','generation','phase','pending','generations','nodes','stale','elapsed','batch_start_calls','proposal_offset']:
    setattr(self,key,s[key])
   self.belief_space=s['belief_space'];self.llm_editor._generation_count=s['editor_count']
   self.llm_editor.gpu_seconds=s['gpu_seconds'];self.llm_editor.wall_seconds=s['llm_wall_seconds'];restore_rng(s['rng'])
  else:seed_everything(config['seed'])
  self.started=time.monotonic()
 def checkpoint(self):
  state={k:getattr(self,k) for k in ['population','generation','phase','pending','generations','nodes','stale','batch_start_calls','proposal_offset']}
  state.update(source_hash=self.source_hash,config_hash=self.config_hash,belief_space=self.belief_space,
   elapsed=self.elapsed+time.monotonic()-self.started,rng=rng_state(),editor_count=self.llm_editor._generation_count,
   gpu_seconds=self.llm_editor.gpu_seconds,llm_wall_seconds=self.llm_editor.wall_seconds,
   unique_oracle_calls=len(self.ledger.rows),committed_log_index=len(self.ledger.rows),oracle_cache=self.ledger.cache,
   cuda_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),pending_offspring=self.pending)
  atomic_pickle(self.directory/'checkpoint_latest',state)
  atomic_json(self.directory/'progress.json',dict(task=self.config['task'],seed=self.config['seed'],status='SEARCH_COMPLETE' if self.phase=='complete' else 'RUNNING',
   generation=self.generation,unique_oracle_calls=len(self.ledger.rows),budget=self.config['max_oracle_calls'],phase=self.phase,
   elapsed_seconds=state['elapsed'],updated=time.time(),pid=os.getpid(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
 def proposal(self,mol,source,parent1=None,parent2=None,**extra):
  return dict(raw_smiles=Chem.MolToSmiles(mol) if mol is not None else None,generation_source=source,
   _mol_binary=mol.ToBinary(Chem.PropertyPickleOptions.AllProps) if mol is not None else None,
   parent_1=parent1,parent_2=parent2,retrieved_scaffold=None,invalid_reason=None if mol is not None else 'operator_returned_none',returned=mol is not None,**extra)
 def prepare_initial(self):
  initial=pd.read_csv(BASE/'initial_populations'/f'seed_{self.config["seed"]}.csv')['canonical_smiles'].tolist()
  if len(initial)!=120 or len(set(initial))!=120:raise RuntimeError('Initial population must contain 120 unique molecules')
  records=[dict(raw_smiles=s,_mol_binary=Chem.MolFromSmiles(s).ToBinary(Chem.PropertyPickleOptions.AllProps),generation_source='initialization',parent_1=None,parent_2=None,retrieved_scaffold=None,returned=True) for s in initial]
  self.pending=dict(records=records,candidate_indices=list(range(120)),requests=[],stats={},initial=True)
  self.batch_start_calls=0;self.phase='evaluate';self.checkpoint()
 def prepare_generation(self):
  # Persist a generation boundary before any stochastic work. A crash during generation replays the same RNG.
  self.checkpoint();records=[];candidate_indices=[]
  stats=dict(crossover_attempts=0,crossover_successful_offspring=0,mutation_attempts=0,mutation_successful_offspring=0)
  for _ in range(max(1,self.offspring_size//3)):
   parents=self._select_single_parents_for_crossover(self.population,2)
   if len(parents)!=2:continue
   stats['crossover_attempts']+=1
   child,operator_error=crossover_attempt(parents[0][1],parents[1][1])
   record=self.proposal(child,'graph_crossover',parents[0][2],parents[1][2])
   if operator_error:
    record.update(invalid_reason='rdkit_crossover_stereo_precondition',operator_error=operator_error)
    stats['crossover_stereo_rejections']=stats.get('crossover_stereo_rejections',0)+1
   records.append(record)
   if child is not None:candidate_indices.append(len(records)-1);stats['crossover_successful_offspring']+=1
  elites=self._select_single_elites_for_llm(self.population,min(max(self.llm_editor_count,1),max(len(self.population),1)))
  self.llm_editor.records=[];self.llm_editor.requests=[]
  if elites:
   constraint=self._get_single_scaffold_constraint_for_llm()
   try:
    output=self.llm_editor.edit([x[1] for x in elites if x[1] is not None],scaffold_constraints=constraint)
   except Exception as exc:
    import selfies
    if not isinstance(exc,selfies.EncoderError):raise
    # Matches original outer-loop handling of unsupported input SELFIES (not an oracle or model error).
    output=[];stats['selfies_input_error']=repr(exc)
    for rec in self.llm_editor.records:rec['returned']=False;rec['discard_reason']='original_editor_batch_aborted_on_unencodable_input'
   offset=len(records);records.extend(self.llm_editor.records)
   for mol in output:
    if mol is not None:
     if not mol.HasProp('_pmo_llm_record'):raise RuntimeError('Untracked BioT5 output')
     candidate_indices.append(offset+mol.GetIntProp('_pmo_llm_record'))
  retries=0
  while len(candidate_indices)<self.offspring_size and retries<self.offspring_size*3:
   parents=self._get_single_selection_pool(self.population)
   if not parents:break
   parent=random.choice(parents);child=mu.mutate(parent[1],mutation_rate=self.mutation_rate)
   records.append(self.proposal(child,'graph_mutation',parent[2]));stats['mutation_attempts']+=1;retries+=1
   if child is not None:candidate_indices.append(len(records)-1);stats['mutation_successful_offspring']+=1
  stats.update(llm_requests=len(self.llm_editor.requests),llm_outputs=len(self.llm_editor.records),
   llm_valid_candidates=sum(r['raw_smiles'] is not None for r in self.llm_editor.records),candidates_before_dedup=len(candidate_indices))
  # Deduplication order is graph crossover, BioT5 outputs, then graph mutation, as in the original Full loop.
  seen=set();unique=[]
  for index,rec in enumerate(records):
   key,mol,reason=canonicalize(rec.get('raw_smiles'));rec.update(canonical_smiles=key,valid=key is not None)
   if reason:rec['invalid_reason']=rec.get('invalid_reason') or reason
   rec['status']='invalid' if key is None else ('editor_batch_discarded' if rec.get('discard_reason') else 'editor_duplicate')
  for index in candidate_indices:
   rec=records[index];key=rec['canonical_smiles']
   if key is None:continue
   if key in seen:rec['status']='batch_duplicate';continue
   seen.add(key);unique.append(index);rec['status']='pending'
  if not unique:
   # Original fallback only reuses already evaluated molecules, never injects fresh random structures.
   for item in self._get_single_selection_pool(self.population,self.offspring_size):
    rec=self.proposal(item[1],'graph_mutation',item[2]);rec['fallback_cache_observation']=True
    records.append(rec);unique.append(len(records)-1)
  stats['candidates_after_dedup']=len(unique)
  self.pending=dict(records=records,candidate_indices=unique,requests=self.llm_editor.requests,stats=stats,initial=False)
  self.batch_start_calls=len(self.ledger.rows);self.phase='evaluate';self.checkpoint()
 def evaluate_pending(self):
  pending=self.pending;records=pending['records'];initial=pending['initial'];data=[]
  # A resumed generation can already have durable scores after its pre-evaluation checkpoint.
  truncated=False
  for index in pending['candidate_indices']:
   rec=records[index]
   if truncated:
    rec['status']='budget_truncated';continue
   key,_,_=canonicalize(rec.get('raw_smiles'))
   existing=self.ledger.cache.get(key)
   if existing and existing['oracle_index']>self.batch_start_calls:
    row=existing;rec.update(canonical_smiles=key,valid=True,status='evaluated',oracle_index=row['oracle_index'],official_score=row['official_score'])
   else:row=self.ledger.score(rec,self.generation,initial)
   if rec.get('status')=='budget_truncated':truncated=True
   if row is not None:
    original_mol=Chem.Mol(rec['_mol_binary']) if rec.get('_mol_binary') is not None else Chem.MolFromSmiles(rec['raw_smiles'])
    data.append((row['official_score'],original_mol,row['canonical_smiles']))
    n=row['oracle_index']
    if n%100==0 and n not in self.nodes:self.nodes[n]=dict(active_scaffold_count=len(self.belief_space.active_mappa),repository_size=len(self.belief_space.knowledge_repository))
  for i,rec in enumerate(records):
   rec.update(run_id=self.config['run_id'],task=self.config['task'],seed=self.config['seed'],generation=self.generation,
    proposal_index=self.proposal_offset+i+1,is_initial=initial)
   if 'valid' not in rec:rec['valid']=canonicalize(rec.get('raw_smiles'))[0] is not None
  if data:self.belief_space.update(data,current_generation=self.generation)
  if initial:self.population=data
  else:self.population=survivor_selection(data,self.belief_space.knowledge_repository,self.population,self.population_size)
  added=len(self.ledger.rows)-self.batch_start_calls
  self.stale=self.stale+1 if added==0 else 0
  stats=dict(pending['stats'],generation=self.generation,is_initial=initial,population_size=len(self.population),
   repository_size=len(self.belief_space.knowledge_repository),active_scaffold_count=len(self.belief_space.active_mappa),
   actual_new_oracle_calls=added,unique_oracle_calls=len(self.ledger.rows),raw_proposals=len(records),
   valid_proposals=sum(bool(x.get('valid')) for x in records),cache_hits=sum(x.get('status')=='cache_hit' for x in records))
  self.generations.append(stats)
  chunk='initial' if initial else f'gen_{self.generation:06d}'
  parquet_atomic(records,self.directory/'chunks'/f'{chunk}_proposals.parquet')
  atomic_json(self.directory/'chunks'/f'{chunk}_prompts.json',pending['requests'])
  self.proposal_offset+=len(records);self.pending=None;self.phase='generate'
  if not initial:self.generation+=1
  self.checkpoint()
  print(json.dumps(dict(task=self.config['task'],seed=self.config['seed'],generation=self.generation,unique_calls=len(self.ledger.rows),new_calls=added,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))),flush=True)
  if self.stale>=self.config['no_progress_generations']:raise RuntimeError('No progress for 100 generations; failed, not completed')
 def execute(self):
  if self.phase=='initialize':self.prepare_initial()
  while len(self.ledger.rows)<self.config['max_oracle_calls'] or self.phase=='evaluate':
   if self.phase=='generate':self.prepare_generation()
   self.evaluate_pending()
  self.elapsed+=time.monotonic()-self.started;self.started=time.monotonic()
  from .outputs import export_run
  export_run(self)
  self.phase='complete';self.checkpoint();self.ledger.close()

