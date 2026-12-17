"""Two prospectively frozen prompt variants; no access to oracle internals."""
import re,time
from collections import Counter
import selfies as sf
from rdkit import Chem
from rdkit.Chem import Descriptors,rdMolDescriptors
from .biot5 import StandardBioT5 as ParentBioT5
from .tasks import OBJECTIVES
from .common import ROOT,read_json
VARIANTS=['objective_preserved', 'task_feedback']
POLICIES=read_json(ROOT/'data/mpo_prompts.json')
TASKS=list(POLICIES)

def formula_counts(formula):
 return {element:int(count or 1) for element,count in re.findall(r'([A-Z][a-z]?)(\d*)',formula)}

def parent_feedback(task,selfies_input):
 mol=Chem.MolFromSmiles(sf.decoder(selfies_input))
 if mol is None:raise ValueError('Input SELFIES did not decode to a valid parent')
 policy=POLICIES[task];family=policy['family']
 if family=='aromatic_ring_feedback':return f'Current parent aromatic rings: {rdMolDescriptors.CalcNumAromaticRings(mol)}; target: 2.'
 if family=='ring_feedback':return f'Current parent rings: {rdMolDescriptors.CalcNumRings(mol)}; target: 3.'
 properties=f'Current parent cLogP: {Descriptors.MolLogP(mol):.3f}; TPSA: {Descriptors.TPSA(mol):.2f}.'
 if family=='threshold_property_feedback':
  if task=='ranolazine_mpo':properties+=f' Fluorine atoms: {sum(a.GetSymbol()=="F" for a in mol.GetAtoms())}; target: 1.'
  return properties
 if family=='formula_feedback':
  counts=Counter(a.GetSymbol() for a in Chem.AddHs(mol).GetAtoms());target=formula_counts(policy['formula'])
  delta={atom:target.get(atom,0)-counts.get(atom,0) for atom in sorted(set(target)|set(counts))}
  changes=', '.join(f'{atom}:{number:+d}' for atom,number in delta.items() if number)
  return f'Current formula: {rdMolDescriptors.CalcMolFormula(mol)}; target: {policy["formula"]}. Target minus current atom counts: {changes or "all zero"}. Positive means add; negative means remove. '+(properties if task=='sitagliptin_mpo' else '')
 raise ValueError('Unknown feedback family')

def build_prompt(task,selfies_input,scaffold,variant,tokenizer=None):
 if task not in TASKS or variant not in VARIANTS:raise ValueError('Unknown task/variant')
 started=time.perf_counter();feedback=parent_feedback(task,selfies_input) if variant=='task_feedback' else ''
 descriptor_seconds=time.perf_counter()-started if variant=='task_feedback' else 0.
 objective='Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that '+OBJECTIVES[task]+'.\n'
 guidance=POLICIES[task]['guidance'] if variant=='task_feedback' else ''
 scaffold_text=''
 if scaffold:
  try:encoded=sf.encoder(scaffold)
  except (ValueError,RuntimeError):encoded=scaffold
  scaffold_text=('Scaffold belief: '+encoded+'. '+('Treat this as a suggestion subordinate to the task objective.' if variant=='task_feedback' else 'Modify side chains or substituents while preserving this scaffold when chemically possible.'))
 suffix=f'\nNow complete the following example -\nInput: <bom>{selfies_input}<eom>\nOutput: '
 # Essential task semantics and complete parent are never silently truncated.
 choices=[('full',scaffold_text,feedback),('omit_optional_scaffold','',feedback),('omit_optional_feedback','','')]
 for mode,scaf,feed in choices:
  text=objective+'\n'.join(x for x in [guidance,feed,scaf] if x)+suffix
  n=len(tokenizer(text,add_special_tokens=True,truncation=False)['input_ids']) if tokenizer is not None else None
  if n is None or n<=512:return text,dict(variant=variant,feedback=feedback,feedback_in_prompt=bool(feed),descriptor_seconds=descriptor_seconds,prompt_compaction=mode,prompt_tokens=n,task_policy=POLICIES[task] if variant=='task_feedback' else None)
 raise ValueError('Essential objective+complete SELFIES exceed512 tokens; refusing silent truncation')

class StandardBioT5(ParentBioT5):
 def __init__(self,config):
  self.variant=config['variant'];self._prompt_metadata=None
  super().__init__(config)
 def _build_prompt(self,task_name,selfies_input,scaffold_constraint=None):
  text,self._prompt_metadata=build_prompt(task_name,selfies_input,scaffold_constraint,self.variant,self.tokenizer)
  return text
 def _generate_candidate_mols(self,*args,**kwargs):
  start=len(self.requests)
  try:return super()._generate_candidate_mols(*args,**kwargs)
  finally:
   for request in self.requests[start:]:request.update(self._prompt_metadata or {})
