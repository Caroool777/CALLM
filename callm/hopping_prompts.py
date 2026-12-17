"""Public structural-constraint feedback; no hidden reference or additional oracle query."""
import time
import selfies as sf
from rdkit import Chem
from .biot5 import StandardBioT5 as ParentBioT5
from .tasks import OBJECTIVES
from .common import ROOT,read_json
VARIANTS=['objective_preserved', 'structure_feedback']
POLICIES=read_json(ROOT/'data/hopping_prompts.json')
TASKS=list(POLICIES)

def match_states(task,mol):
 if task not in TASKS or mol is None:raise ValueError('Invalid task or parent')
 return {name:bool(mol.HasSubstructMatch(Chem.MolFromSmarts(item['smarts']))) for name,item in POLICIES[task]['patterns'].items()}

def parent_feedback(task,selfies_input):
 mol=Chem.MolFromSmiles(sf.decoder(selfies_input));states=match_states(task,mol)
 if task=='deco_hop':
  core='Core present: retain it; edit substituents.' if states['core'] else 'Core missing: create the specified aminoquinazoline core with its oxygen substituent and exact substitution pattern.'
  return core+' Remove methyl sulfone and benzothiazolylamino decorations when present. Current forbidden matches: '+str(int(states['deco1']))+', '+str(int(states['deco2']))+'.'
 deco='Decoration present: retain its connected chain and benzothiazolylamino pattern.' if states['decoration'] else 'Decoration missing: create the specified carbon-carbon-carbon-oxygen chain connected through the specified carbon path to benzothiazolylamino.'
 return deco+(' Forbidden core present: replace it.' if states['core'] else 'Forbidden core absent: keep it absent.')+' Change the central scaffold as needed; do not lock an unrelated retrieved core.'

def build_prompt(task,selfies_input,scaffold,variant,tokenizer=None):
 if task not in TASKS or variant not in VARIANTS:raise ValueError('Unknown task/variant')
 started=time.perf_counter();feedback=parent_feedback(task,selfies_input) if variant=='structure_feedback' else ''
 states=match_states(task,Chem.MolFromSmiles(sf.decoder(selfies_input))) if feedback else {}
 descriptor_seconds=time.perf_counter()-started if feedback else 0.
 objective='Definition: You are given a molecule SELFIES. Generate a SELFIES molecule that '+OBJECTIVES[task]+'.\n'
 scaffold_text=''
 if scaffold:
  try:encoded=sf.encoder(scaffold)
  except (ValueError,RuntimeError):encoded=scaffold
  scaffold_text='Scaffold belief: '+encoded+'. '+('Optional suggestion; task constraints take priority.' if feedback else 'Modify substituents while preserving this scaffold when chemically possible.')
 suffix=f'\nInput: <bom>{selfies_input}<eom>\nOutput: '
 # Structure feedback is essential to this intervention, never silently dropped.
 for mode,scaf in [('full',scaffold_text),('omit_optional_scaffold','')]:
  text=objective+feedback+('\n'+scaf if scaf else '')+suffix
  n=len(tokenizer(text,add_special_tokens=True,truncation=False)['input_ids']) if tokenizer else None
  if n is None or n<=512:return text,dict(variant=variant,feedback=feedback,feedback_in_prompt=bool(feedback),descriptor_seconds=descriptor_seconds,match_states=states,prompt_compaction=mode,prompt_tokens=n,task_policy=POLICIES[task] if feedback else None)
 raise ValueError('Essential objective, structural feedback and full parent exceed512 tokens')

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
