"""Durable, ordered oracle ledger. One process and one cache per run."""
import json,os,time
from pathlib import Path
from .official_oracle import canonicalize

class Ledger:
 def __init__(self,path,oracle,config):
  self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
  self.oracle=oracle;self.config=config;self.rows=[];self.cache={};self.attempts=0;self.failures=0;self.seconds=0.
  self.recovery=[]
  if self.path.exists():
   data=self.path.read_bytes();lines=data.splitlines(keepends=True)
   for i,line in enumerate(lines):
    if not line.endswith(b'\n'):
     # Never silently discard an uncertain write. Preserve evidence and stop.
     raise RuntimeError('Incomplete oracle journal record; manual evidence-preserving recovery required')
    event=json.loads(line)
    if event['event']=='attempt':self.attempts+=1
    elif event['event']=='failure':self.failures+=1
    elif event['event']=='evaluation':
     row=event['row'];key=row['canonical_smiles']
     if key in self.cache or row['oracle_index']!=len(self.rows)+1:raise RuntimeError('Corrupt evaluation journal')
     self.rows.append(row);self.cache[key]=row;self.seconds+=event['seconds']
   if self.attempts!=len(self.rows)+self.failures:
    raise RuntimeError('Unresolved physical oracle attempt; resume prohibited until investigated')
  self.file=self.path.open('a',buffering=1)
 def append(self,event):
  self.file.write(json.dumps(event,allow_nan=False)+'\n');self.file.flush();os.fsync(self.file.fileno())
 def score(self,record,generation,is_initial=False):
  key,mol,reason=canonicalize(record.get('raw_smiles'))
  record.update(canonical_smiles=key,valid=key is not None,invalid_reason=reason or record.get('invalid_reason'))
  if key is None:record['status']='invalid';return None
  if key in self.cache:
   row=self.cache[key];record.update(status='cache_hit',oracle_index=row['oracle_index'],official_score=row['official_score']);return row
  if len(self.rows)>=self.config['max_oracle_calls']:
   record['status']='budget_truncated';return None
  self.attempts+=1;self.append(dict(event='attempt',physical_index=self.attempts,canonical_smiles=key,time=time.time()))
  start=time.perf_counter()
  try:value=self.oracle.score(key)
  except Exception as exc:
   self.failures+=1;self.append(dict(event='failure',physical_index=self.attempts,error=repr(exc)));raise
  elapsed=time.perf_counter()-start;self.seconds+=elapsed
  from rdkit.Chem.Scaffolds import MurckoScaffold
  scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol,includeChirality=False)
  row=dict(run_id=self.config['run_id'],task=self.config['task'],seed=self.config['seed'],oracle_index=len(self.rows)+1,
   generation=generation,canonical_smiles=key,oracle_input_smiles=key,raw_smiles=record['raw_smiles'],official_score=value,
   generation_source=record['generation_source'],parent_1=record.get('parent_1'),parent_2=record.get('parent_2'),
   murcko_scaffold=scaffold,retrieved_scaffold=record.get('retrieved_scaffold'),is_initial=is_initial,evaluation_timestamp=time.time())
  self.append(dict(event='evaluation',row=row,seconds=elapsed));self.rows.append(row);self.cache[key]=row
  record.update(status='evaluated',oracle_index=row['oracle_index'],official_score=value)
  return row
 def close(self):self.file.close()
