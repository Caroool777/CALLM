"""Exact TDC names and unmodified official scalar scores, with observable errors."""
import contextlib,importlib,importlib.metadata,math,os
from pathlib import Path
from .common import ROOT,BASE,REGISTRY
_PROCESS_TASK=None

def canonicalize(smiles):
 from rdkit import Chem
 if not isinstance(smiles,str) or not smiles.strip():return None,None,'empty'
 mol=Chem.MolFromSmiles(smiles)
 if mol is None:return None,None,'MolFromSmiles_failed'
 try:key=Chem.MolToSmiles(mol)
 except Exception as exc:return None,None,'MolToSmiles_failed:'+repr(exc)
 if not key or Chem.MolFromSmiles(key) is None:return None,None,'canonical_key_not_reparseable'
 return key,mol,None

@contextlib.contextmanager
def asset_directory():
 previous=Path.cwd();path=BASE/'assets';path.mkdir(exist_ok=True)
 try:os.chdir(path);yield
 finally:os.chdir(previous)

def official_instance(task):
 global _PROCESS_TASK
 if task not in REGISTRY:raise ValueError('Task not in the exact 23-task registry: '+task)
 if _PROCESS_TASK is not None and _PROCESS_TASK!=task:
  raise RuntimeError('Use a fresh process for each task: TDC 0.4.17 caches hopping globals across tasks')
 if importlib.metadata.version('PyTDC')!='0.4.17':raise RuntimeError('Oracle version differs from locked PyTDC 0.4.17')
 from tdc import Oracle
 from tdc.metadata import oracle_names
 if task not in oracle_names:raise ValueError('Exact official name unavailable')
 with asset_directory():
  oracle=Oracle(name=REGISTRY[task]['oracle_name'])
  module=importlib.import_module('tdc.chem_utils.oracle.oracle')
  if task=='gsk3b':module.gsk3_model=module.load_gsk3b_model()
  if task=='drd2':module.drd2_model=module.load_drd2_model()
 if oracle.name not in [task,task+'_current']:raise RuntimeError('TDC fuzzy match changed requested oracle')
 _PROCESS_TASK=task
 return oracle

class OfficialScalarOracle:
 def __init__(self,task):
  self.task=task;self.oracle=official_instance(task);self.calls=0;self.failures=0;self.last_error=None
  self.oracle.default_property=float('nan')
  original=self.oracle.evaluator_func
  def observed(*args,**kwargs):
   try:return original(*args,**kwargs)
   except Exception as exc:self.last_error=repr(exc);raise
  self.oracle.evaluator_func=observed
 def score(self,canonical_smiles):
  from rdkit import Chem
  if Chem.MolFromSmiles(canonical_smiles) is None:raise ValueError('Invalid oracle input')
  self.calls+=1;self.last_error=None
  value=self.oracle(canonical_smiles)
  try:
   if hasattr(value,'shape') and value.shape!=():raise ValueError('Non-scalar oracle score')
   value=float(value)
   if not math.isfinite(value) or not 0<=value<=1:raise ValueError('Official score is nonfinite or outside [0,1]')
  except Exception as exc:
   self.failures+=1;raise RuntimeError(f'{self.task}: official oracle failed: {self.last_error or exc}') from exc
  return value
