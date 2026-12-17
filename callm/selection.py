"""Original CALLM initialization, memory configuration and parent selection."""
import random
from abc import ABC
from rdkit import Chem
from .belief_space import BeliefSpace
from .editor import create_molecule_editor, LLMBackendFactory

class CulturalAlgorithmBase(ABC):
    TASK_NAME = "base"
    VALID_ABLATION_MODES = {"full"}

    def __init__(self, oracle_func, task_name=None, max_oracle_calls=500,
                 boredom_threshold=15, boredom_penalty=0.1, boredom_decay=0.01,
                 similarity_threshold=0.7, similarity_penalty=0.05, device=None,
                 ablation_mode="full"):
        """
        初始化优化器
        
        :param oracle_func: Oracle 评分函数
        :param task_name: 任务名称（用于 BioT5 prompt）
        :param max_oracle_calls: 最大 Oracle 调用次数
        :param boredom_threshold: 无聊度阈值
        :param boredom_penalty: 无聊度惩罚值
        :param boredom_decay: 惩罚衰减速度
        :param similarity_threshold: 相似性阈值（0-1），超过此值的骨架会被惩罚
        :param similarity_penalty: 相似性惩罚系数
        :param device: 指定 GPU 设备 (如 "cuda:0", "cuda:1")，默认自动选择
        """
        self.oracle = oracle_func
        self.task_name = task_name or self.TASK_NAME
        self.max_oracle_calls = max_oracle_calls
        self.current_oracle_calls = 0
        self.ablation_mode = self._normalize_ablation_mode(ablation_mode)
        self.seed = None
        self.run_config = {}
        self.runtime_seconds = 0.0
        self._validate_ablation_mode()
        self.device = device  # 保存设备信息
        
        # 无聊度机制参数
        self.boredom_threshold = boredom_threshold
        self.boredom_penalty = boredom_penalty
        self.boredom_decay = boredom_decay
        
        # 相似性惩罚参数
        self.similarity_threshold = similarity_threshold
        self.similarity_penalty = similarity_penalty
        
        # 初始化 LLM 后端 - 使用多样性生成配置
        self.llm_editor = create_molecule_editor(
            backend=LLMBackendFactory.get_default_backend(),
            task=self.task_name,
            num_return_sequences=3,
            num_beams=5,
            temperature=0.8,
            do_sample=True,
            device=device
        )
        
        # BioT5 每代处理的精英分子数量
        self.llm_editor_count = 10
        
        # 【文化算法核心】初始化信念空间
        self.belief_space = BeliefSpace(
            capacity=20,
            scaffold_threshold=0.5,
            min_scaffold_samples=2,
            boredom_threshold=boredom_threshold,
            boredom_penalty=boredom_penalty,
            boredom_decay=boredom_decay,
            similarity_threshold=similarity_threshold,
            similarity_penalty=similarity_penalty
        )
        
        self.population_size = 50
        self.offspring_size = 30
        self.mutation_rate = 0.5
        
        # Oracle 缓存，避免重复评估
        self.score_cache = {}
        
        # 记录所有经 Oracle 评估过的唯一分子，用于 AUC / Top-K 统计
        # 这里保留 score=0 的分子，避免 top-100 AUC 在早期被异常抬高。
        self.all_discovered = []  # [(score, canonical_smiles, oracle_call_idx), ...]
        
        # 记录收敛曲线数据：(oracle_calls, top_10_avg_score)
        self.convergence_data = []  # [(oracle_calls, avg_score), ...]
        self.convergence_log_freq = 10  # 每隔多少次记录一次
        
        # 是否启用骨架约束的 Prompt（文化算法 Influence）
        self.use_scaffold_constraint = True
        
        # 【子结构约束模式】用于 scaffold_hop 等任务
        self.use_substructure_constraint = False
        self.required_substructure = None

    def apply_config(self, config):
        """
        从配置字典应用参数
        
        :param config: 配置字典
        """
        self.run_config = dict(config)
        self.ablation_mode = self._normalize_ablation_mode(config.get("ablation_mode", "full"))
        self.seed = config.get("seed", None)
        self.max_oracle_calls = config.get("max_oracle_calls", self.max_oracle_calls)
        self._validate_ablation_mode()

        self.llm_editor = LLMBackendFactory.create_from_config(config)
        self.llm_editor.set_task(self.task_name)
        self.llm_editor_count = config.get(
            "llm_elite_count",
            config.get("llm_editor_count", config.get("biot5_elite_count", self.llm_editor_count))
        )
        
        # 种群参数
        self.population_size = config.get("pop_size", self.population_size)
        self.offspring_size = int(self.population_size * config.get("crossover_rate", 0.8))
        
        # 信念空间配置（支持新旧两种键名）
        belief_capacity = config.get("belief_capacity", self.population_size // 2)
        scaffold_threshold = config.get("scaffold_threshold", 
                                        config.get("belief_space_scaffold_threshold", 0.5))
        min_scaffold_samples = config.get("min_scaffold_samples", 2)
        
        # 相似性惩罚配置
        self.similarity_threshold = config.get("similarity_threshold", self.similarity_threshold)
        self.similarity_penalty = config.get("similarity_penalty", self.similarity_penalty)
        
        # 无聊度机制配置（从配置文件读取）
        self.boredom_threshold = config.get("boredom_threshold", self.boredom_threshold)
        self.boredom_penalty = config.get("boredom_penalty", self.boredom_penalty)
        self.boredom_decay = config.get("boredom_decay", self.boredom_decay)
        belief_boredom_penalty = 0.0 if self.ablation_mode == "no_diversity_penalty" else self.boredom_penalty
        belief_similarity_penalty = 0.0 if self.ablation_mode == "no_diversity_penalty" else self.similarity_penalty
        
        # 变异率配置（从配置文件读取）
        self.mutation_rate = config.get("mutation_rate", self.mutation_rate)
        
        # 【子结构约束模式】用于 scaffold_hop 等任务
        self.use_substructure_constraint = config.get("use_substructure_constraint", False)
        self.required_substructure = config.get("required_substructure", None)
        
        self.belief_space = BeliefSpace(
            capacity=belief_capacity,
            scaffold_threshold=scaffold_threshold,
            min_scaffold_samples=min_scaffold_samples,
            boredom_threshold=self.boredom_threshold,
            boredom_penalty=belief_boredom_penalty,
            boredom_decay=self.boredom_decay,
            similarity_threshold=self.similarity_threshold,
            similarity_penalty=belief_similarity_penalty,
            use_substructure_constraint=self.use_substructure_constraint,
            required_substructure=self.required_substructure
        )
        
        self.use_scaffold_constraint = config.get("use_scaffold_constraint", True)
        
        # 打印配置摘要
        print(f"LLM Editor 参数: elite_count={self.llm_editor_count}")
        print(f"信念空间: capacity={belief_capacity}, "
              f"scaffold_threshold={scaffold_threshold}, "
              f"min_samples={min_scaffold_samples}, "
              f"use_constraint={self.use_scaffold_constraint}")
        print(f"无聊度机制: threshold={self.boredom_threshold}, "
              f"penalty={self.boredom_penalty}, "
              f"decay={self.boredom_decay}")
        print(f"相似性惩罚: threshold={self.similarity_threshold}, "
              f"penalty={self.similarity_penalty}")
        print(f"Ablation mode: {self.ablation_mode}")
        if self.ablation_mode == "no_diversity_penalty":
            print("Diversity penalties disabled: boredom_penalty=0, similarity_penalty=0")
        print(f"变异率: mutation_rate={self.mutation_rate}")
        
        # 【子结构约束模式】打印配置
        if self.use_substructure_constraint:
            print(f"🔬 子结构约束模式: 已启用")
            print(f"   必需子结构: {self.required_substructure}")
            print(f"   骨架约束: {'禁用 (使用子结构约束代替)' if not self.use_scaffold_constraint else '启用'}")

    def _validate_ablation_mode(self):
        if self.ablation_mode not in self.VALID_ABLATION_MODES:
            raise ValueError(
                f"Unsupported single-objective ablation_mode={self.ablation_mode}. "
                f"Valid modes: {sorted(self.VALID_ABLATION_MODES)}"
            )

    def _normalize_ablation_mode(self, mode):
        if mode == "no_biot5":
            return "no_llm"
        return mode or "full"

    def _canonicalize_mol(self, mol):
        if mol is None:
            return None
        try:
            smi = Chem.MolToSmiles(mol, canonical=True)
            return smi or None
        except Exception:
            return None

    def _data_from_all_discovered(self):
        rows = []
        for score, smi, _ in self.all_discovered:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                rows.append((float(score), mol, Chem.MolToSmiles(mol, canonical=True)))
        return rows

    def _get_single_selection_pool(self, population_data, k=None):
        """Build the selection pool for each single-objective ablation mode.

        no_belief_space bypasses belief-space memory and uses a transient top-score
        pool from current population plus all_discovered. Other modes prefer the
        belief-space repository and fall back to the current population.
        """
        if self.ablation_mode == "no_belief_space":
            pool = list(population_data or []) + self._data_from_all_discovered()
        else:
            pool = list(getattr(self.belief_space, "knowledge_repository", []) or [])
            if not pool:
                pool = list(population_data or [])
        pool = [x for x in pool if x is not None and x[1] is not None]
        pool = sorted(pool, key=lambda x: float(x[0]), reverse=True)
        seen = set()
        unique = []
        for item in pool:
            if item[2] in seen:
                continue
            seen.add(item[2])
            unique.append(item)
        return unique[:k] if k is not None else unique

    def _select_single_parents_for_crossover(self, population_data, n_parents=2):
        """Select crossover parents, with GA disabled in no_ga_operators mode."""
        if self.ablation_mode == "no_ga_operators":
            return []
        if self.ablation_mode == "no_belief_space":
            pool = self._get_single_selection_pool(population_data)
            return random.sample(pool, n_parents) if len(pool) >= n_parents else []
        parents = self.belief_space.get_exemplars(n_parents)
        if len(parents) < n_parents:
            pool = self._get_single_selection_pool(population_data)
            return random.sample(pool, n_parents) if len(pool) >= n_parents else []
        return parents

    def _select_single_elites_for_llm(self, population_data, elite_count):
        """Select LLM elites according to the active ablation mode."""
        if self.ablation_mode == "no_llm":
            return []
        if self.ablation_mode == "no_belief_space":
            return sorted(list(population_data or []), key=lambda x: float(x[0]), reverse=True)[:elite_count]
        elites = self.belief_space.get_exemplars(elite_count)
        if not elites:
            elites = self._get_single_selection_pool(population_data, elite_count)
        return elites

    def _get_single_scaffold_constraint_for_llm(self):
        """Return LLM scaffold/substructure constraint, or None when that influence is ablated."""
        if self.ablation_mode in {"no_belief_space", "no_scaffold_influence", "no_llm"}:
            return None
        if self.use_substructure_constraint and self.required_substructure:
            print(f"  [Substructure] Using substructure constraint: {self.required_substructure}")
            return self.required_substructure
        if self.use_scaffold_constraint:
            top_scaffolds = self.belief_space.get_best_scaffold(top_k=1)
            if top_scaffolds:
                constraint = top_scaffolds[0][0]
                print(f"  [Scaffold] Using scaffold constraint: {constraint[:40]}...")
                return constraint
        return None
