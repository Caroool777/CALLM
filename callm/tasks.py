"""Official task wording and original scaffold-conditioned prompt policy."""
from .common import REGISTRY
OBJECTIVES={
'qed':'has higher drug-likeness measured by the official QED score',
'jnk3':'has greater predicted JNK3 inhibitory activity',
'drd2':'has greater predicted dopamine receptor D2 activity',
'gsk3b':'has greater predicted GSK3 beta inhibitory activity',
'mestranol_similarity':'has greater atom-pair similarity to Mestranol, with similarity at least 0.75 achieving the official maximum similarity score',
'albuterol_similarity':'has greater FCFP4 similarity to Albuterol, with similarity at least 0.75 achieving the official maximum similarity score',
'celecoxib_rediscovery':'has greater ECFP4 similarity to Celecoxib for molecular rediscovery',
'thiothixene_rediscovery':'has greater ECFP4 similarity to Thiothixene for molecular rediscovery',
'troglitazone_rediscovery':'has greater ECFP4 similarity to Troglitazone for molecular rediscovery',
'median1':'jointly resembles Camphor and Menthol using the geometric mean of their ECFP4 similarities',
'median2':'jointly resembles Tadalafil and Sildenafil using the geometric mean of their ECFP6 similarities',
'perindopril_mpo':'jointly maximizes ECFP4 similarity to Perindopril and has two aromatic rings (Gaussian width 0.5)',
'ranolazine_mpo':'jointly improves atom-pair similarity to Ranolazine up to 0.7, TPSA up to at least 95, cLogP up to at least 7, and fluorine count near one',
'sitagliptin_mpo':'jointly has low ECFP4 similarity to Sitagliptin (Gaussian centered at zero, width 0.1), cLogP and TPSA close to Sitagliptin, and molecular formula C16H15F6N5O',
'amlodipine_mpo':'jointly maximizes ECFP4 similarity to Amlodipine and has three rings (Gaussian width 0.5)',
'fexofenadine_mpo':'jointly improves atom-pair similarity to Fexofenadine up to 0.8, TPSA to at least 90, and cLogP to at most 4',
'osimertinib_mpo':'jointly improves FCFP4 similarity to Osimertinib up to 0.8, keeps ECFP6 similarity at most 0.85, TPSA at least 100, and cLogP at most 1',
'zaleplon_mpo':'jointly maximizes ECFP4 similarity to Zaleplon and matches molecular formula C19H17N3O2',
'isomers_c7h8n2o2':'matches molecular formula C7H8N2O2, including individual atom counts and total atom count',
'isomers_c9h10n2o2pf2cl':'matches molecular formula C9H10N2O2PF2Cl, including individual atom counts and total atom count',
'deco_hop':'performs decoration hopping: retains the public core SMARTS [#7]-c1n[c;h1]nc2[c;h1]c(-[#8])[c;h0][c;h1]c12, removes decorations CS([#6])(=O)=O and [#7]-c1ccc2ncsc2c1, and preserves reference pharmacophore similarity',
'scaffold_hop':'performs scaffold hopping: retains the public decoration SMARTS [#6]-[#6]-[#6]-[#8]-[#6]~[#6]~[#6]~[#6]~[#6]-[#7]-c1ccc2ncsc2c1, avoids the core SMARTS [#7]-c1n[c;h1]nc2[c;h1]c(-[#8])[c;h0][c;h1]c12, and preserves reference pharmacophore similarity',
'valsartan_smarts':'matches the public SMARTS CN(C=O)Cc1ccc(c2ccccc2)cc1 and has cLogP, TPSA and Bertz complexity close to the official Sitagliptin property targets',
}
GENERIC='Definition: You are given a molecule SELFIES. The scaffold {scaffold} has been identified as useful belief-space knowledge for this task. Generate a new SELFIES molecule by modifying side chains or substituents while preserving the scaffold when chemically possible.\n\n'

def prompt(task,selfies_input,scaffold=None):
 if task not in REGISTRY:raise ValueError(task)
 if scaffold:
  import selfies as sf
  try:encoded=sf.encoder(scaffold)
  except (ValueError,RuntimeError):encoded=scaffold
  definition=GENERIC.format(scaffold=encoded)
 else:definition='Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that '+OBJECTIVES[task]+'.\n\n'
 return definition+f'Now complete the following example -\nInput: <bom>{selfies_input}<eom>\nOutput: '

