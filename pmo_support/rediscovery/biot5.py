"""
BioT5 分子编辑模型 - 文化算法增强版

支持动态 Prompt 约束，可以将信念空间中的骨架知识注入到生成过程中，
实现"保留骨架，优化侧链"的填空题模式。

核心改进：
1. 支持传入自定义 scaffold_constraint（骨架约束）
2. 动态构建包含骨架信息的 Prompt
3. 实现文化算法的 Influence（影响）机制
"""

from typing import List, Optional, Dict, Union
from transformers import T5Tokenizer, T5ForConditionalGeneration
import selfies as sf
from rdkit import Chem

try:
    import torch
except ImportError as e:
    raise ImportError("PyTorch is required for BioT5. Install it with: pip install torch") from e


class BioT5:
    def __init__(
        self,
        num_beams: int = 5,
        num_return_sequences: int = 3,
        temperature: float = 0.8,
        do_sample: bool = True,
        device: Optional[str] = None,
        model_name: str = "QizhiPei/biot5-base-text2mol"
    ) -> None:
        """
        初始化 BioT5 模型，支持多样性生成配置。
        
        Args:
            num_beams: Beam search 的 beam 数量，越大生成越多样但更慢，默认 5
            num_return_sequences: 每个输入分子生成多少个候选分子，默认 3
            temperature: 温度参数，越高生成越随机/多样 (0.5-1.2 推荐)，默认 0.8
            do_sample: 是否启用采样，True 时 temperature 才生效，默认 True
            device: 指定运行设备 (如 "cuda:0", "cuda:1", "cpu")，默认自动选择
            model_name: Hugging Face 模型路径，默认 "QizhiPei/biot5-base-text2mol"
        
        Raises:
            ValueError: 如果参数值无效
            RuntimeError: 如果模型加载失败
        """
        # 参数验证
        if num_beams < 1:
            raise ValueError(f"num_beams must be >= 1, got {num_beams}")
        if num_return_sequences < 1:
            raise ValueError(f"num_return_sequences must be >= 1, got {num_return_sequences}")
        if not 0 < temperature <= 2.0:
            raise ValueError(f"temperature should be in (0, 2.0], got {temperature}")
        
        print("Loading BioT5 model... (This may take a while)")
        
        # 设备选择和验证
        if device is not None:
            if device.startswith("cuda"):
                try:
                    torch.cuda.get_device_properties(device)
                    self.device = device
                except RuntimeError:
                    print(f"[warn] Device {device} not available, falling back to CPU")
                    self.device = "cpu"
            else:
                self.device = device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"BioT5 使用设备: {self.device}")
        
        # 加载模型
        try:
            self.tokenizer = T5Tokenizer.from_pretrained(model_name, trust_remote_code=True, revision="a924f57898bbf2d32fd27a1e6270f8775654dccb")
            self.model = T5ForConditionalGeneration.from_pretrained(model_name, trust_remote_code=True, revision="a924f57898bbf2d32fd27a1e6270f8775654dccb").to(self.device)
        except Exception as e:
            raise RuntimeError(f"Failed to load model {model_name}: {e}") from e

        # 多样性生成参数
        self.num_beams = num_beams
        self.num_return_sequences = num_return_sequences
        self.temperature = temperature
        self.do_sample = do_sample
        self.model_name = model_name
        
        print(f"[info] BioT5 配置: num_beams={num_beams}, num_return_sequences={num_return_sequences}, "
              f"temperature={temperature}, do_sample={do_sample}")

        # 基础任务描述（无骨架约束时使用）
        self.task2description = {
            'jnk3': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that is a greater inhibitor of JNK3.\n\n',
            'qed': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule with higher drug-likeness (QED score). The molecule should have better molecular weight, lipophilicity, hydrogen bond donors/acceptors, polar surface area, and rotatable bonds.\n\n',
            'gsk3b': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that is a greater inhibitor of GSK3β.\n\n',
            'drd2': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that is a greater agonist of the dopamine receptor D2.\n\n',
            'lrrk2': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that is a stronger inhibitor of LRRK2 kinase. Focus on improving LRRK2 inhibitory activity while maintaining a chemically reasonable small-molecule structure.\n\n',
            'isomers_c7h8n2o2': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that matches the molecular formula C7H8N2O2. The generated molecule must have exactly 7 carbon atoms, 8 hydrogen atoms, 2 nitrogen atoms, and 2 oxygen atoms.\n\n',
            'isomers_c9h10n2o2pf2cl': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that matches the molecular formula C9H10N2O2PF2Cl. The generated molecule must have exactly 9 carbon atoms, 10 hydrogen atoms, 2 nitrogen atoms, 2 oxygen atoms, 1 phosphorus atom, 2 fluorine atoms, and 1 chlorine atom.\n\n',
            'deco_hop': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule by modifying the decorations (side chains and substituents) while preserving the core scaffold structure. The goal is to improve molecular properties through decoration hopping.\n\n',
            'scaffold_hop': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule containing the benzothiazole substructure (c1ccc2ncsc2c1) with a DIFFERENT core scaffold from the reference. The goal is to discover novel chemical entities that preserve the benzothiazole pharmacophore.\n\n',
            'valsartan_smarts': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that contains the key pharmacophore patterns of Valsartan (an angiotensin II receptor blocker). The molecule should contain the tetrazole-biphenyl motif which is essential for ARB activity.\n\n',
            'celecoxib_rediscovery': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that is structurally similar to Celecoxib (a selective COX-2 inhibitor). Target Celecoxib SMILES: Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1. The target molecule Celecoxib contains a pyrazole core with a trifluoromethyl group, a tolyl substituent, and a sulfonamide-phenyl group. Try to generate molecules with high Tanimoto similarity to Celecoxib.\n\n',
            'thiothixene_rediscovery': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that is structurally similar to Thiothixene (a thioxanthene antipsychotic drug). Target Thiothixene SMILES: CN(C)S(=O)(=O)c1ccc2Sc3ccccc3C(=CCCN4CCN(C)CC4)c2c1. The target molecule Thiothixene contains a thioxanthene tricyclic core, a piperazine ring, and a dimethylsulfonamide group. Try to generate molecules with high Tanimoto similarity to Thiothixene.\n\n',
            'troglitazone_rediscovery': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that is structurally similar to Troglitazone (a thiazolidinedione antidiabetic drug). Target Troglitazone SMILES: Cc1c(C)c2OC(C)(COc3ccc(CC4SC(=O)NC4=O)cc3)CCc2c(C)c1O. The target molecule Troglitazone contains a thiazolidinedione ring, a chromane moiety, and a phenoxy linker. Try to generate molecules with high Tanimoto similarity to Troglitazone.\n\n',
            'albuterol_similarity': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that is structurally similar to Albuterol (a β2-adrenergic receptor agonist bronchodilator). The target molecule Albuterol contains a phenylethanol core with a tert-butylamine group and hydroxymethyl substituent. Try to generate molecules with high Tanimoto similarity to Albuterol.\n\n',
            'mestranol_similarity': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that is structurally similar to Mestranol (a synthetic estrogen). The target molecule Mestranol contains a steroid backbone with a methoxy group at C3 and an ethynyl group at C17. Try to generate molecules with high Tanimoto similarity to Mestranol.\n\n',
            'median1': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that is structurally similar to BOTH Camphor (a bicyclic ketone terpenoid) AND Menthol (a cyclic monoterpene alcohol). The goal is to create molecules that share structural features with both reference compounds. The score is based on the geometric mean of Tanimoto similarities to Camphor (CC1(C)C2CCC1(C)C(=O)C2) and Menthol (CC(C)C1CCC(C)CC1O).\n\n',
            'median2': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that is structurally similar to BOTH Tadalafil (a PDE5 inhibitor for erectile dysfunction) AND Sildenafil (another PDE5 inhibitor). The goal is to create molecules that share structural features with both reference compounds. The score is based on the geometric mean of Tanimoto similarities to Tadalafil and Sildenafil.\n\n',
            # 多目标优化任务
            'sitagliptin_mpo': 'Definition: You are given a molecule SELFIES. Your job is to generate a SELFIES molecule that optimizes multiple properties for Sitagliptin-like characteristics: (1) High structural similarity to Sitagliptin (a DPP-4 inhibitor), (2) TPSA around 80-100, (3) LogP in range 1-3, (4) 2-3 fluorine atoms for metabolic stability. Balance all objectives simultaneously.\n\n',
        }
        
        # 带骨架约束的任务描述模板（文化算法核心）
        self.task2constrained_description = {
            'jnk3': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as highly effective for JNK3 inhibition (Belief Knowledge). '
                'Your job is to generate a new SELFIES molecule by modifying ONLY the side chains '
                'while strictly preserving the core scaffold structure to improve JNK3 inhibition.\n\n'
            ),
            'qed': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as having high drug-likeness (Belief Knowledge). '
                'Your job is to generate a new SELFIES molecule by modifying ONLY the side chains '
                'while strictly preserving the core scaffold structure to improve drug-likeness (QED score).\n\n'
            ),
            'gsk3b': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as highly effective for GSK3β inhibition (Belief Knowledge). '
                'Your job is to generate a new SELFIES molecule by modifying ONLY the side chains '
                'while strictly preserving the core scaffold structure to improve GSK3β inhibition.\n\n'
            ),
            'drd2': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as highly effective for DRD2 agonist activity (Belief Knowledge). '
                'Your job is to generate a new SELFIES molecule by modifying ONLY the side chains '
                'while strictly preserving the core scaffold structure to improve DRD2 agonist activity.\n\n'
            ),
            'lrrk2': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as highly effective for LRRK2 kinase inhibition (Belief Knowledge). '
                'Your job is to generate a new SELFIES molecule by modifying ONLY the side chains '
                'while strictly preserving the core scaffold structure to improve LRRK2 kinase inhibition.\n\n'
            ),
            'isomers_c7h8n2o2': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as a valid structure for C7H8N2O2 isomers (Belief Knowledge). '
                'Your job is to generate a new SELFIES molecule by modifying the structure '
                'while ensuring the molecular formula remains exactly C7H8N2O2 (7 carbons, 8 hydrogens, 2 nitrogens, 2 oxygens).\n\n'
            ),
            'isomers_c9h10n2o2pf2cl': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as a valid structure for C9H10N2O2PF2Cl isomers (Belief Knowledge). '
                'Your job is to generate a new SELFIES molecule by modifying the structure '
                'while ensuring the molecular formula remains exactly C9H10N2O2PF2Cl (9 carbons, 10 hydrogens, 2 nitrogens, 2 oxygens, 1 phosphorus, 2 fluorines, 1 chlorine).\n\n'
            ),
            'deco_hop': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as highly effective (Belief Knowledge). '
                'Your job is to generate a new SELFIES molecule by performing decoration hopping - '
                'modifying ONLY the side chains and substituents while strictly preserving the core scaffold structure to improve molecular properties.\n\n'
            ),
            'scaffold_hop': (
                'Definition: You are given a molecule SELFIES. '
                'CRITICAL: The molecule MUST contain the benzothiazole substructure {scaffold} (Belief Knowledge). '
                'Your job is to generate a new SELFIES molecule that: '
                '1) Contains the benzothiazole ring (c1ccc2ncsc2c1) as a required pharmacophore, '
                '2) Has a DIFFERENT overall scaffold from the reference quinazoline structure, '
                '3) Maintains the propyl-ether linker connected to the benzothiazole. '
                'This is scaffold hopping with substructure constraint.\n\n'
            ),
            'valsartan_smarts': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as effective for Valsartan-like activity (Belief Knowledge). '
                'Your job is to generate a new SELFIES molecule by modifying the structure '
                'while preserving the key tetrazole-biphenyl pharmacophore pattern essential for angiotensin II receptor blocking activity.\n\n'
            ),
            'celecoxib_rediscovery': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as structurally similar to Celecoxib (Belief Knowledge). '
                'Target Celecoxib SMILES: Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1. '
                'Celecoxib is a selective COX-2 inhibitor with a pyrazole core, trifluoromethyl group, tolyl substituent, and sulfonamide-phenyl group. '
                'Your job is to generate a new SELFIES molecule by modifying the structure '
                'while preserving the key structural features to maximize Tanimoto similarity to Celecoxib.\n\n'
            ),
            'thiothixene_rediscovery': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as structurally similar to Thiothixene (Belief Knowledge). '
                'Target Thiothixene SMILES: CN(C)S(=O)(=O)c1ccc2Sc3ccccc3C(=CCCN4CCN(C)CC4)c2c1. '
                'Thiothixene is a thioxanthene antipsychotic drug with a tricyclic thioxanthene core, piperazine ring, and dimethylsulfonamide group. '
                'Your job is to generate a new SELFIES molecule by modifying the structure '
                'while preserving the key structural features to maximize Tanimoto similarity to Thiothixene.\n\n'
            ),
            'troglitazone_rediscovery': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as structurally similar to Troglitazone (Belief Knowledge). '
                'Target Troglitazone SMILES: Cc1c(C)c2OC(C)(COc3ccc(CC4SC(=O)NC4=O)cc3)CCc2c(C)c1O. '
                'Troglitazone is a thiazolidinedione antidiabetic drug with a thiazolidinedione ring, chromane moiety, and phenoxy linker. '
                'Your job is to generate a new SELFIES molecule by modifying the structure '
                'while preserving the key structural features to maximize Tanimoto similarity to Troglitazone.\n\n'
            ),
            'albuterol_similarity': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as structurally similar to Albuterol (Belief Knowledge). '
                'Albuterol is a β2-adrenergic receptor agonist bronchodilator with a phenylethanol core, tert-butylamine group, and hydroxymethyl substituent. '
                'Your job is to generate a new SELFIES molecule by modifying the structure '
                'while preserving the key structural features to maximize Tanimoto similarity to Albuterol.\n\n'
            ),
            'mestranol_similarity': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as structurally similar to Mestranol (Belief Knowledge). '
                'Mestranol is a synthetic estrogen with a steroid backbone, methoxy group at C3, and ethynyl group at C17. '
                'Your job is to generate a new SELFIES molecule by modifying the structure '
                'while preserving the key structural features to maximize Tanimoto similarity to Mestranol.\n\n'
            ),
            'median1': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as sharing structural features with both Camphor and Menthol (Belief Knowledge). '
                'Camphor is a bicyclic ketone terpenoid and Menthol is a cyclic monoterpene alcohol. '
                'Your job is to generate a new SELFIES molecule by modifying the structure '
                'while preserving key features that provide similarity to BOTH Camphor (CC1(C)C2CCC1(C)C(=O)C2) and Menthol (CC(C)C1CCC(C)CC1O) to maximize the geometric mean of Tanimoto similarities.\n\n'
            ),
            'median2': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as sharing structural features with both Tadalafil and Sildenafil (Belief Knowledge). '
                'Tadalafil and Sildenafil are both PDE5 inhibitors used for erectile dysfunction treatment. '
                'Your job is to generate a new SELFIES molecule by modifying the structure '
                'while preserving key features that provide similarity to BOTH Tadalafil and Sildenafil to maximize the geometric mean of Tanimoto similarities.\n\n'
            ),
            # 多目标优化任务
            'sitagliptin_mpo': (
                'Definition: You are given a molecule SELFIES. '
                'The core scaffold {scaffold} has been identified as effective for Sitagliptin-like multi-property optimization (Belief Knowledge). '
                'Sitagliptin is a DPP-4 inhibitor used for type 2 diabetes treatment. '
                'Your job is to generate a new SELFIES molecule by modifying ONLY the side chains '
                'while strictly preserving the core scaffold structure to optimize MULTIPLE objectives simultaneously:\n'
                '1. Structural similarity to Sitagliptin\n'
                '2. TPSA around 80-100\n'
                '3. LogP in range 1-3\n'
                '4. 2-3 fluorine atoms for metabolic stability\n\n'
            ),
        }
        
        self.task: Optional[tuple] = None

    def set_task(self, task_name: str) -> None:
        """
        设置优化任务。
        
        Args:
            task_name: 任务名称 (qed, jnk3, gsk3b, drd2, lrrk2 等)
        
        Raises:
            ValueError: 如果任务名称不存在
        """
        if task_name not in self.task2description:
            raise ValueError(f"Task {task_name} not found. Available tasks: {list(self.task2description.keys())}")
        self.task = (task_name,)
        print(f"[info] Task set to: {task_name}")

    def _build_prompt(
        self,
        task_name: str,
        selfies_input: str,
        scaffold_constraint: Optional[str] = None
    ) -> str:
        """
        构建动态 Prompt，支持骨架约束。
        
        这是文化算法的核心 - Influence（影响）机制：
        将信念空间中的骨架知识注入到 Prompt 中，指导 BioT5 生成。
        
        Args:
            task_name: 任务名称 (qed, jnk3, gsk3b, drd2, lrrk2 等)
            selfies_input: 输入分子的 SELFIES 表示
            scaffold_constraint: 骨架约束 SMILES（来自信念空间），可选
        
        Returns:
            完整的模型输入字符串
        
        Raises:
            ValueError: 如果 SELFIES 编码失败
        """
        if scaffold_constraint:
            # 将骨架 SMILES 转换为 SELFIES 以便模型理解
            try:
                scaffold_selfies = sf.encoder(scaffold_constraint)
            except (ValueError, RuntimeError) as e:
                print(f"[warn] Failed to encode scaffold {scaffold_constraint}: {e}")
                raise ValueError(f"Cannot encode scaffold: {e}") from e
            
            # 使用带骨架约束的 Prompt 模板
            task_definition = self.task2constrained_description.get(
                task_name, 
                self.task2description.get(task_name, '')
            ).format(scaffold=scaffold_selfies)
        else:
            # 无约束时使用基础 Prompt
            task_definition = self.task2description.get(task_name, '')
        
        task_input = f'Now complete the following example -\nInput: <bom>{selfies_input}<eom>\nOutput: '
        return task_definition + task_input

    def edit(
        self,
        smiles_list: List,
        scaffold_constraints: Optional[Union[str, List[str]]] = None
    ) -> List:
        """
        编辑分子列表，生成多样化的候选分子。
        
        【文化算法增强版】支持骨架约束，实现"保留骨架，优化侧链"的填空题模式。
        
        Args:
            smiles_list: RDKit Mol 对象列表
            scaffold_constraints: 骨架约束（SMILES 字符串），可选
                - None: 所有分子不使用约束
                - str: 所有分子使用同一个约束
                - list: 每个分子使用对应的约束
        
        Returns:
            编辑后的 Mol 对象列表（每个输入可能生成多个输出）
        
        Raises:
            RuntimeError: 如果 task 未设置
        """
        if not self.task:
            raise RuntimeError("Error: Task not set for BioT5. Call set_task() first.")
            
        task_name = self.task[0]
        # 确保 key 存在
        if task_name not in self.task2description:
            raise ValueError(f"Task {task_name} not found in task descriptions.")
        
        # 处理 scaffold_constraints 参数
        if scaffold_constraints is None:
            constraints = [None] * len(smiles_list)
        elif isinstance(scaffold_constraints, str):
            constraints = [scaffold_constraints] * len(smiles_list)
        else:
            constraints = list(scaffold_constraints)
            # 确保长度一致
            if len(constraints) < len(smiles_list):
                constraints.extend([None] * (len(smiles_list) - len(constraints)))
            elif len(constraints) > len(smiles_list):
                print(f"[warn] More constraints ({len(constraints)}) than molecules ({len(smiles_list)}), "
                      f"truncating constraints")
                constraints = constraints[:len(smiles_list)]

        editted_molecules = []
        for i, MOL in enumerate(smiles_list):
            if MOL is None: 
                continue
            SMILES = Chem.MolToSmiles(MOL, canonical=True)

            try:
                selfies_input = sf.encoder(SMILES)
            except (ValueError, RuntimeError) as e:
                print(f"[warn] Cannot encode SMILES {SMILES}: {e}")
                continue
            
            # 【核心改进】使用动态 Prompt 构建
            scaffold = constraints[i] if i < len(constraints) else None
            try:
                model_input = self._build_prompt(task_name, selfies_input, scaffold)
            except ValueError as e:
                print(f"[error] Failed to build prompt: {e}")
                continue
            
            input_ids = self.tokenizer(model_input, return_tensors="pt").input_ids.to(self.device)
            
            # 配置多样性生成参数
            generation_config = self.model.generation_config
            generation_config.max_length = 512
            
            # 根据是否采样选择不同的生成策略
            if self.do_sample:
                # 使用温度采样 + beam search 生成多样化输出
                outputs = self.model.generate(
                    input_ids,
                    max_length=512,
                    num_beams=self.num_beams,
                    num_return_sequences=self.num_return_sequences,
                    do_sample=True,
                    temperature=self.temperature,
                    top_k=50,
                    top_p=0.95,
                    early_stopping=True
                )
            else:
                # 纯 beam search（确定性）
                outputs = self.model.generate(
                    input_ids,
                    max_length=512,
                    num_beams=self.num_beams,
                    num_return_sequences=self.num_return_sequences,
                    early_stopping=True
                )
            
            # 处理多个输出序列
            for output in outputs:
                output_selfies = self.tokenizer.decode(output, skip_special_tokens=True).replace(' ', '')
                
                if not output_selfies:
                    print("[warn] Empty SELFIES generated")
                    continue
                
                try:
                    output_smiles = sf.decoder(output_selfies)
                    mol = Chem.MolFromSmiles(output_smiles)
                    if mol:
                        editted_molecules.append(mol)
                    else:
                        print(f"[warn] Invalid SMILES generated: {output_smiles}")
                except (ValueError, RuntimeError) as e:
                    print(f"[warn] Decoding error: {e}")
                    continue
                    
        return editted_molecules


if __name__ == "__main__":
    try:
        model = BioT5()
        
        # 设置任务
        model.set_task('qed')
        
        # 测试无约束模式
        print("=== 无约束模式 ===")
        result = model.edit([Chem.MolFromSmiles("CC(O)CC(=O)C(=O)O")])
        print(f"[info] 生成分子数: {len(result)}")
        
        # 测试骨架约束模式
        print("\n=== 骨架约束模式 ===")
        result = model.edit(
            [Chem.MolFromSmiles("c1ccccc1NC(=O)C")],
            scaffold_constraints="c1ccccc1"  # 苯环骨架
        )
        print(f"[info] 生成分子数: {len(result)}")
    except Exception as e:
        print(f"[error] {e}")
        import traceback
        traceback.print_exc()
