"""Frozen BioT5 generation and candidate provenance."""
import time
from rdkit import Chem
from .common import REGISTRY
from .editor import BioT5Backend
from .tasks import OBJECTIVES,prompt

class StandardBioT5(BioT5Backend):
 def __init__(self,config):
  super().__init__(device=config['device']);self.apply_config(config);self.set_task(config['task']);self.task2description={t:OBJECTIVES[t] for t in REGISTRY}
  self.records=[];self.requests=[];self.gpu_seconds=0.;self.wall_seconds=0.;self.failure=None;self.context=None
 def _build_prompt(self,task_name,selfies_input,scaffold_constraint=None):return prompt(task_name,selfies_input,scaffold_constraint)
 def _ensure_model_loaded(self):
  super()._ensure_model_loaded()
  self.model.requires_grad_(False);self.model.eval()
  if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise RuntimeError('Language model is not frozen')
 def _candidate_to_mol(self,candidate_selfies):
  mol=super()._candidate_to_mol(candidate_selfies)
  rec=dict(raw_selfies=candidate_selfies,raw_smiles=Chem.MolToSmiles(mol) if mol is not None else None,
    _mol_binary=mol.ToBinary(Chem.PropertyPickleOptions.AllProps) if mol is not None else None,
    parent_1=self.context['input_smiles'],parent_2=None,retrieved_scaffold=self.context['scaffold'],generation_source='biot5_edit',returned=False,
    invalid_reason=None if mol is not None else 'SELFIES_decode_or_RDKit_failed')
  self.records.append(rec)
  if mol is not None:mol.SetIntProp('_pmo_llm_record',len(self.records)-1)
  return mol
 def _generate_candidate_mols(self,task_prompt,input_smiles,input_selfies,scaffold_constraint=None):
  self._ensure_model_loaded();self.context=dict(input_smiles=input_smiles,input_selfies=input_selfies,prompt=task_prompt,scaffold=scaffold_constraint)
  self.requests.append(dict(self.context));torch=self._torch;start=time.time();gpu_start=gpu_end=None
  if str(self.device).startswith('cuda'):
   gpu_start=torch.cuda.Event(enable_timing=True);gpu_end=torch.cuda.Event(enable_timing=True);gpu_start.record()
  try:
   result=super()._generate_candidate_mols(task_prompt,input_smiles,input_selfies,scaffold_constraint)
   for mol in result:
    if mol.HasProp('_pmo_llm_record'):self.records[mol.GetIntProp('_pmo_llm_record')]['returned']=True
   return result
  except Exception as exc:self.failure=repr(exc);raise
  finally:
   self.wall_seconds+=time.time()-start
   if gpu_end is not None:gpu_end.record();torch.cuda.synchronize();self.gpu_seconds+=gpu_start.elapsed_time(gpu_end)/1000
 def edit(self,*args,**kwargs):
  self.failure=None
  result=super().edit(*args,**kwargs)
  if self.failure:raise RuntimeError('BioT5 infrastructure/generation failure: '+self.failure)
  return result
