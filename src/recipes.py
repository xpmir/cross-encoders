"""Typed per-recipe configuration hierarchy and dynamic factory for training recipes.

Each training recipe family is a ``@configuration()`` subclass of :class:`BaseRecipe`
with a ``Literal[...]`` ``name`` discriminator and only the parameters valid for that
recipe. Because Experimaestro's ``validate_attrs`` uses Pydantic with ``extra="forbid"``,
passing an invalid parameter for a given recipe raises ``ValidationError`` immediately.

Usage in YAML::

    recipe:
      name: infoNCE_LateOn
      negatives_per_query: 7
      temperature: 1.0
      sampled_inbatch_negs: 7
      kl_weight: 0.5
"""

import logging
import math
from typing import Any, Dict, List, Literal, Optional, Type, Union, get_args, get_origin

from attrs import field
from experimaestro.experiments.cli import validate_attrs
from experimaestro.experiments.grid import GridSearch, finalize_config
from xpm_torch.trainers import LossTrainer
from xpmir.papers import configuration

logger = logging.getLogger(__name__)

RECIPE_REGISTRY: Dict[str, Type["BaseRecipe"]] = {}


@configuration()
class BaseRecipe:
    """Abstract base class for all training recipes."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        name_ann = cls.__annotations__.get("name")
        if name_ann is None:
            return
        if get_origin(name_ann) is Literal:
            for literal_val in get_args(name_ann):
                if not isinstance(literal_val, str):
                    raise TypeError(
                        f"[{cls.__name__}] Recipe name Literal must contain strings, got {literal_val!r}."
                    )
                if literal_val in RECIPE_REGISTRY and RECIPE_REGISTRY[literal_val] is not cls:
                    raise ValueError(
                        f"Duplicate recipe registration for name '{literal_val}': "
                        f"{RECIPE_REGISTRY[literal_val].__name__} vs {cls.__name__}."
                    )
                RECIPE_REGISTRY[literal_val] = cls

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BaseRecipe":
        """Dynamically instantiate and strictly validate a recipe subclass from a dict."""
        if not isinstance(data, dict):
            raise TypeError(
                f"BaseRecipe.from_dict expected a dict, got {type(data).__name__}."
            )
        if "name" not in data or not data["name"]:
            raise ValueError(
                f"Recipe configuration dict is missing required key 'name'. "
                f"Accepted recipes: {sorted(RECIPE_REGISTRY.keys())}"
            )
        recipe_name = str(data["name"])
        target_cls = RECIPE_REGISTRY.get(recipe_name)
        if target_cls is None:
            raise ValueError(
                f"Unknown recipe name: '{recipe_name}'. "
                f"Accepted recipes: {sorted(RECIPE_REGISTRY.keys())}"
            )
        instance = validate_attrs(target_cls, data)
        finalize_config(instance)
        return instance

    def validate(self) -> None:
        """Validate concrete scalar parameter values (called after grid finalization)."""

    def build_trainer(self, cfg: Any) -> LossTrainer:
        """Build the Experimaestro LossTrainer for this recipe."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement build_trainer(cfg)."
        )


@configuration()
class PairwiseMSMarcoRecipe(BaseRecipe):
    """MS MARCO v1 pairwise docpairs training with pointwise BCE or pairwise Hinge loss."""

    name: Literal["bce", "hingeLoss"] = "bce"

    def build_trainer(self, cfg: Any) -> LossTrainer:
        import training_utils as tu
        from xpm_torch.losses.pairwise import HingeLoss, PointwiseCrossEntropyLoss
        from xpmir.letor.trainers.pairwise import PairwiseTrainer

        launcher_preprocessing = tu.find_launcher(cfg.preprocessing.requirements)
        lossfn = (
            PointwiseCrossEntropyLoss.C()
            if self.name == "bce"
            else HingeLoss.C()
        )
        return PairwiseTrainer.C(
            lossfn=lossfn,
            sampler=tu.msmarco_v1_docpairs_efficient_sampler(
                sample_rate=cfg.learner.sample_rate,
                sample_max=cfg.learner.sample_max,
                launcher=launcher_preprocessing,
            ),
            batch_size=cfg.learner.optimization.batch_size,
        )


@configuration()
class MarginMSERecipe(BaseRecipe):
    """Pairwise Margin-MSE distillation (Hofstätter et al. 2020)."""

    name: Literal["marginMSE"] = "marginMSE"

    def build_trainer(self, cfg: Any) -> LossTrainer:
        import training_utils as tu
        from xpmir.letor.distillation.pairwise import (
            DistillationPairwiseTrainer,
            MSEDifferenceLoss,
        )

        return DistillationPairwiseTrainer.C(
            batch_size=cfg.learner.optimization.batch_size,
            sampler=tu.msmarco_hofstaetter_ensemble_hard_negatives(),
            lossfn=MSEDifferenceLoss.C(),
        )


@configuration()
class Colbertv2ListwiseRecipe(BaseRecipe):
    """Listwise training with ColBERTv2 or RankDistiLLM sampled negatives."""

    name: Literal[
        "BCE_Colbertv2Neg",
        "hingeLoss_Colbertv2Neg",
        "infoNCE_Colbertv2Neg",
        "infoNCE_RankDistiLLM",
    ] = "infoNCE_Colbertv2Neg"

    normalize_docs_per_batch: GridSearch[bool] = True
    """Whether to normalize batch_size so docs per batch match optimization.batch_size."""

    passages_per_query: GridSearch[int] = 8
    """Number of passages per query sampled from the negative pool."""

    def validate(self) -> None:
        if self.passages_per_query < 2:
            raise ValueError(
                f"[{self.name}] passages_per_query must be >= 2, got {self.passages_per_query}."
            )

    def build_trainer(self, cfg: Any) -> LossTrainer:
        import training_utils as tu
        from xpmir.letor.distillation.listwise import (
            DistillationListwiseTrainer,
            ListwiseBCE,
            ListwiseHingeLoss,
            ListwiseSoftmaxCrossEntropy,
        )

        passages_per_query = self.passages_per_query
        batch_size = cfg.learner.optimization.batch_size

        if self.normalize_docs_per_batch:
            batch_size = batch_size // passages_per_query
            logger.warning(
                f"normalized batch size to {batch_size} to get {batch_size * passages_per_query} docs per batch"
            )
        else:
            logger.warning(
                f"Not normalizing docs per batch, {passages_per_query} docs x {batch_size} = {batch_size * passages_per_query} docs per batch"
            )

        if self.name in ("infoNCE_Colbertv2Neg", "infoNCE_RankDistiLLM"):
            loss_fn = ListwiseSoftmaxCrossEntropy.C()
        elif self.name == "hingeLoss_Colbertv2Neg":
            loss_fn = ListwiseHingeLoss.C()
        else:
            loss_fn = ListwiseBCE.C()

        if self.name == "infoNCE_RankDistiLLM":
            sampler = tu.msmarco_rankdistillm_sampled_colbert50(
                passages_per_query=passages_per_query
            )
        else:
            sampler = tu.msmarco_colbertv2_annotated(
                passages_per_query=passages_per_query
            )

        return DistillationListwiseTrainer.C(
            sampler=sampler,
            lossfn=loss_fn,
            batch_size=batch_size,
        )


@configuration()
class RankDistiLLMListwiseRecipe(BaseRecipe):
    """Full top-50 listwise distillation from RankDistiLLM (DistillRankNet or ADR-MSE)."""

    name: Literal["distillRankNET", "ADR_MSE"] = "distillRankNET"

    def build_trainer(self, cfg: Any) -> LossTrainer:
        import training_utils as tu
        from xpmir.letor.distillation.listwise import (
            ADR_MSE,
            DistillRankNetLoss,
            DistillationListwiseTrainer,
        )

        if self.name == "distillRankNET":
            logger.warning(
                "Using loss function DistillRankNET, switching to batch size = 1 (i.e. 50 passages per batch)."
            )
            lossfn = DistillRankNetLoss.C()
        else:
            logger.warning(
                "Using loss function ADR_MSE, switching to batch size = 1 (i.e. 50 passages per batch)."
            )
            lossfn = ADR_MSE.C()

        return DistillationListwiseTrainer.C(
            batch_size=1,
            sampler=tu.msmarco_rankdistillm_colbert_top50(),
            lossfn=lossfn,
        )


@configuration()
class InfoNCEMSMarcoRecipe(BaseRecipe):
    """MS MARCO v1 pairwise InfoNCE with Cartesian in-batch negatives."""

    name: Literal["infoNCE"] = "infoNCE"

    normalize_docs_per_batch: GridSearch[bool] = True
    """Whether to normalize batch_size so scored pairs match optimization.batch_size."""

    def build_trainer(self, cfg: Any) -> LossTrainer:
        import training_utils as tu
        from xpm_torch.losses.batchwise import SoftmaxCrossEntropy
        from xpmir.letor.samplers import PairwiseInBatchNegativesSampler
        from xpmir.letor.trainers.batchwise import BatchwiseTrainer

        passages_per_query = 2  # PairwiseItem has 1 positive + 1 hard negative
        batch_size = cfg.learner.optimization.batch_size

        if self.normalize_docs_per_batch:
            queries_squared = max(1, batch_size // passages_per_query)
            batch_size = max(1, math.isqrt(queries_squared))
            docs_per_batch = batch_size * passages_per_query
            pairs_per_batch = batch_size * docs_per_batch
            logger.info(
                f"[infoNCE] Normalized batch size to {batch_size} queries with in-batch negatives "
                f"to get {pairs_per_batch} pairs scored per batch ({docs_per_batch} unique docs: "
                f"{batch_size} positives + {batch_size} hard negatives, "
                f"Cartesian matrix shape: ({batch_size}, {docs_per_batch}))"
            )
        else:
            docs_per_batch = batch_size * passages_per_query
            pairs_per_batch = batch_size * docs_per_batch
            logger.warning(
                f"[infoNCE] Not normalizing per batch: {batch_size} queries x {passages_per_query} docs = "
                f"{docs_per_batch} docs per batch ({pairs_per_batch} pairs scored)"
            )

        return BatchwiseTrainer.C(
            sampler=PairwiseInBatchNegativesSampler.C(
                sampler=tu.msmarco_v1_docpairs_efficient_sampler(),
            ),
            lossfn=SoftmaxCrossEntropy.C(),
            batch_size=batch_size,
            hooks=[],
        )


@configuration()
class MixedbreadMSERecipe(BaseRecipe):
    """Pointwise MSE distillation on cross-encoder/ettin-reranker-v1-data teacher scores."""

    name: Literal["MSE_mixedbread_large"] = "MSE_mixedbread_large"

    subset_exclude: List[str] = field(factory=list)
    """Ettin dataset subset names to exclude from training."""

    def build_trainer(self, cfg: Any) -> LossTrainer:
        import training_utils as tu
        from configuration import ScorerType
        from datamaestro_ir.config.cross_encoder.ettin_reranker_v1_data import CONFIGS
        from pointwise_distillation import (
            PointwiseDistillationSampler,
            PointwiseDistillationTrainer,
            PointwiseMSELoss,
        )

        excluded = set(self.subset_exclude)
        selected_configs = [name for name in CONFIGS if name not in excluded]
        if not selected_configs:
            raise ValueError("All Ettin subsets are excluded. Nothing to train on!")

        shuffled_dataset_config = tu.build_ettin_reranker_v1_data(
            tuple(selected_configs),
            seed=cfg.seed,
            requirements=cfg.preprocessing.requirements,
            download=True,
        )

        scorer_type = cfg.scorer_type
        if isinstance(scorer_type, ScorerType):
            scorer_type = scorer_type.value

        if scorer_type == ScorerType.stMultiVectorEncoder.value:
            teacher_scale = 0.02
            teacher_bias = 0.70
            logger.info(
                f"STMultiVectorEncoder detected: scaling teacher scores with scale={teacher_scale}, bias={teacher_bias} to align with MeanMaxSim range."
            )
            lossfn = PointwiseMSELoss.C(
                teacher_scale=teacher_scale, teacher_bias=teacher_bias
            )
        else:
            lossfn = PointwiseMSELoss.C()

        return PointwiseDistillationTrainer.C(
            sampler=PointwiseDistillationSampler.C(dataset=shuffled_dataset_config),
            lossfn=lossfn,
            batch_size=cfg.learner.optimization.batch_size,
        )


@configuration()
class MixedbreadPearsonRecipe(BaseRecipe):
    """Pointwise Pearson correlation distillation (1 - r) on Ettin teacher scores."""

    name: Literal["pearson_mixedbread_large"] = "pearson_mixedbread_large"

    subset_exclude: List[str] = field(factory=list)
    """Ettin dataset subset names to exclude from training."""

    pearson_eps: GridSearch[float] = 1e-6
    """Numerical stability epsilon added to variance to prevent zero-variance collapse."""

    def validate(self) -> None:
        if self.pearson_eps <= 0:
            raise ValueError(
                f"[pearson_mixedbread_large] pearson_eps must be > 0, got {self.pearson_eps}."
            )

    def build_trainer(self, cfg: Any) -> LossTrainer:
        import training_utils as tu
        from configuration import ScorerType
        from datamaestro_ir.config.cross_encoder.ettin_reranker_v1_data import CONFIGS
        from pointwise_distillation import (
            PointwiseDistillationSampler,
            PointwiseDistillationTrainer,
        )

        excluded = set(self.subset_exclude)
        selected_configs = [name for name in CONFIGS if name not in excluded]
        if not selected_configs:
            raise ValueError("All Ettin subsets are excluded. Nothing to train on!")

        shuffled_dataset_config = tu.build_ettin_reranker_v1_data(
            tuple(selected_configs),
            seed=cfg.seed,
            requirements=cfg.preprocessing.requirements,
            download=True,
        )

        scorer_type = cfg.scorer_type
        if isinstance(scorer_type, ScorerType):
            scorer_type = scorer_type.value

        logger.info(
            f"Using PearsonLoss (1 - r) with eps={self.pearson_eps} for {scorer_type} distillation on Ettin dataset."
        )
        lossfn = tu.PearsonLoss.C(eps=self.pearson_eps)

        return PointwiseDistillationTrainer.C(
            sampler=PointwiseDistillationSampler.C(dataset=shuffled_dataset_config),
            lossfn=lossfn,
            batch_size=cfg.learner.optimization.batch_size,
        )


@configuration()
class InfoNCELateOnRecipe(BaseRecipe):
    """InfoNCE (+ optional additive KL divergence distillation) on LightOn fine-tuning data."""

    name: Literal["infoNCE_LateOn"] = "infoNCE_LateOn"

    subset_exclude: List[str] = field(factory=list)
    """LightOn dataset subset names to exclude from training."""

    normalize_docs_per_batch: GridSearch[bool] = True
    """Whether to normalize batch_size so scored pairs/docs match optimization.batch_size."""

    negatives_per_query: GridSearch[int] = 7
    """Number of mined hard negatives sampled per query (1..10)."""

    temperature: GridSearch[float] = 0.02
    """Temperature scaling factor τ for InfoNCE loss."""

    in_batch_negatives: GridSearch[bool] = True
    """Whether to use full Cartesian in-batch negatives (overridden to False if sampled_inbatch_negs is set)."""

    sampled_inbatch_negs: GridSearch[Optional[int]] = None
    """Number of in-batch negatives sampled per query in listwise mode (None = disabled; >=0 overrides in_batch_negatives)."""

    kl_weight: GridSearch[float] = 0.0
    """Weight λ_KL for the additive KL divergence term: L = L_InfoNCE + kl_weight * L_KL (0.0 disables KL)."""

    kl_student_temperature: GridSearch[float] = 1.0
    """Temperature τ_S applied to student logits in the KL divergence term (default: 1.0)."""

    kl_teacher_temperature: GridSearch[float] = 1.0
    """Temperature τ_T applied to teacher logits (mxbai-rerank-large-v2) in the KL divergence term (default: 1.0)."""

    def validate(self) -> None:
        if not (1 <= self.negatives_per_query <= 10):
            raise ValueError(
                f"negatives_per_query must be between 1 and 10 for ai.lighton.embeddings_fine_tuning "
                f"(which has 10 mined negatives per query), got {self.negatives_per_query}"
            )
        if self.temperature <= 0:
            raise ValueError(
                f"infonce_temperature must be > 0, got {self.temperature}"
            )
        if self.sampled_inbatch_negs is not None and self.sampled_inbatch_negs < 0:
            raise ValueError(
                f"sampled_inbatch_negs must be >= 0 or None, got {self.sampled_inbatch_negs}"
            )
        if self.kl_weight < 0:
            raise ValueError(
                f"kl_weight must be >= 0, got {self.kl_weight}"
            )
        if self.kl_student_temperature <= 0:
            raise ValueError(
                f"kl_student_temperature must be > 0, got {self.kl_student_temperature}"
            )
        if self.kl_teacher_temperature <= 0:
            raise ValueError(
                f"kl_teacher_temperature must be > 0, got {self.kl_teacher_temperature}"
            )

    def build_trainer(self, cfg: Any) -> LossTrainer:
        import training_utils as tu
        from configuration import ScorerType
        from datamaestro_ir.config.ai.lighton.embeddings_fine_tuning import CONFIGS
        from infonce_kl import (
            BatchwiseInfoNCEKLLoss,
            DistillationBatchwiseTrainer,
            ListwiseInfoNCEKLLoss,
        )
        from samplers import LateOnFineTuningSampler
        from xpm_torch.losses.batchwise import SoftmaxCrossEntropy
        from xpmir.letor.distillation.listwise import (
            DistillationListwiseTrainer,
            ListwiseSoftmaxCrossEntropy,
        )
        from xpmir.letor.trainers.batchwise import BatchwiseTrainer

        excluded = set(self.subset_exclude)
        selected_configs = [name for name in CONFIGS if name not in excluded]
        if not selected_configs:
            raise ValueError(
                "All LightOn fine-tuning subsets are excluded. Nothing to train on!"
            )

        in_batch_negatives = self.in_batch_negatives
        if self.sampled_inbatch_negs is not None and in_batch_negatives:
            logger.warning(
                f"[infoNCE_LateOn] in_batch_negatives is True but sampled_inbatch_negs is set to {self.sampled_inbatch_negs}. "
                "Overriding in_batch_negatives to False (using listwise trainer instead of Cartesian product)."
            )
            in_batch_negatives = False
            cfg.in_batch_negatives = False

        effective_sampled_negs = (
            self.sampled_inbatch_negs if self.sampled_inbatch_negs is not None else 0
        )
        passages_per_query = 1 + self.negatives_per_query + effective_sampled_negs
        batch_size = cfg.learner.optimization.batch_size

        if self.normalize_docs_per_batch:
            if effective_sampled_negs > 0:
                batch_size = max(1, batch_size // passages_per_query)
                docs_per_batch = batch_size * passages_per_query
                pairs_per_batch = docs_per_batch
                logger.info(
                    f"[infoNCE_LateOn] Normalized batch size to {batch_size} queries (listwise with {effective_sampled_negs} sampled in-batch negs) "
                    f"to get {pairs_per_batch} pairs scored per batch ({passages_per_query} docs/query: "
                    f"1 pos + {self.negatives_per_query} hard + {effective_sampled_negs} in-batch)"
                )
            elif in_batch_negatives:
                cartesian_passages = 1 + self.negatives_per_query
                queries_squared = max(1, batch_size // cartesian_passages)
                batch_size = max(1, math.isqrt(queries_squared))
                docs_per_batch = batch_size * cartesian_passages
                pairs_per_batch = batch_size * docs_per_batch
                logger.info(
                    f"[infoNCE_LateOn] Normalized batch size to {batch_size} queries with Cartesian in-batch negatives "
                    f"to get {pairs_per_batch} pairs scored per batch ({docs_per_batch} unique docs: "
                    f"{batch_size} positives + {batch_size * self.negatives_per_query} hard negatives, "
                    f"Cartesian matrix shape: ({batch_size}, {docs_per_batch}))"
                )
            else:
                batch_size = max(1, batch_size // passages_per_query)
                docs_per_batch = batch_size * passages_per_query
                pairs_per_batch = docs_per_batch
                logger.info(
                    f"[infoNCE_LateOn] Normalized batch size to {batch_size} queries (no in-batch negatives) "
                    f"to get {pairs_per_batch} pairs/docs per batch"
                )
        else:
            cartesian_passages = 1 + self.negatives_per_query
            docs_per_batch = (
                batch_size * cartesian_passages
                if in_batch_negatives
                else batch_size * passages_per_query
            )
            pairs_per_batch = (
                batch_size * docs_per_batch if in_batch_negatives else docs_per_batch
            )
            logger.warning(
                f"[infoNCE_LateOn] Not normalizing per batch: {batch_size} queries -> {pairs_per_batch} pairs scored"
            )

        shuffled_dataset_config = tu.build_lateon_fine_tuning_data(
            tuple(selected_configs),
            seed=cfg.seed,
            requirements=cfg.preprocessing.requirements,
            download=True,
        )

        use_kl = self.kl_weight > 0.0
        sampler_kwargs: Dict[str, Any] = {
            "dataset": shuffled_dataset_config,
            "negatives_per_query": self.negatives_per_query,
            "seed": cfg.seed,
        }
        if use_kl:
            sampler_kwargs["use_teacher_scores"] = True
        sampler = LateOnFineTuningSampler.C(**sampler_kwargs)

        scorer_type = cfg.scorer_type
        if isinstance(scorer_type, ScorerType):
            scorer_type = scorer_type.value

        if (
            use_kl
            and scorer_type == ScorerType.stMultiVectorEncoder.value
            and self.kl_student_temperature == 1.0
        ):
            logger.warning(
                "[infoNCE_LateOn] Using KL distillation with stMultiVectorEncoder and "
                "kl_student_temperature=1.0. Multi-vector MeanMaxSim scores are in [0, 1]; "
                "consider setting a smaller kl_student_temperature (e.g. 0.02)."
            )

        num_kl_docs = 1 + self.negatives_per_query

        if effective_sampled_negs > 0:
            if use_kl:
                logger.info(
                    f"Using infoNCE_LateOn + KL (listwise + sampled in-batch negs): "
                    f"batch_size={batch_size}, negatives_per_query={self.negatives_per_query}, "
                    f"sampled_inbatch_negs={effective_sampled_negs}, temperature={self.temperature}, "
                    f"kl_weight={self.kl_weight}, kl_student_temp={self.kl_student_temperature}, "
                    f"kl_teacher_temp={self.kl_teacher_temperature}, num_kl_docs={num_kl_docs}"
                )
                lossfn = ListwiseInfoNCEKLLoss.C(
                    temperature=self.temperature,
                    kl_weight=self.kl_weight,
                    kl_student_temperature=self.kl_student_temperature,
                    kl_teacher_temperature=self.kl_teacher_temperature,
                    num_kl_docs=num_kl_docs,
                )
            else:
                logger.info(
                    f"Using infoNCE_LateOn with listwise trainer + sampled in-batch negatives: "
                    f"batch_size={batch_size}, negatives_per_query={self.negatives_per_query}, "
                    f"sampled_inbatch_negs={effective_sampled_negs}, "
                    f"passages_per_query={passages_per_query}, "
                    f"temperature={self.temperature}"
                )
                lossfn = ListwiseSoftmaxCrossEntropy.C(temperature=self.temperature)

            return DistillationListwiseTrainer.C(
                sampler=sampler,
                lossfn=lossfn,
                batch_size=batch_size,
                sampled_inbatch_negs=effective_sampled_negs,
                hooks=[],
            )

        elif in_batch_negatives:
            if scorer_type in (
                ScorerType.stCrossEncoder.value,
                ScorerType.hfCrossScorer.value,
            ):
                logger.warning(
                    f"[infoNCE_LateOn] scorer_type='{scorer_type}' with in_batch_negatives=True (Cartesian) "
                    f"will score a ({batch_size}, {batch_size * (1 + self.negatives_per_query)}) Cartesian product matrix "
                    "of query-document pairs. Consider setting sampled_inbatch_negs > 0 or in_batch_negatives=False for Cross-Encoders."
                )
            if use_kl:
                logger.info(
                    f"Using infoNCE_LateOn + KL (Cartesian in-batch + hard negatives): "
                    f"batch_size={batch_size}, negatives_per_query={self.negatives_per_query}, "
                    f"matrix_shape=({batch_size}, {batch_size * (1 + self.negatives_per_query)}), "
                    f"temperature={self.temperature}, kl_weight={self.kl_weight}, "
                    f"kl_student_temp={self.kl_student_temperature}, kl_teacher_temp={self.kl_teacher_temperature}"
                )
                return DistillationBatchwiseTrainer.C(
                    sampler=sampler,
                    lossfn=BatchwiseInfoNCEKLLoss.C(
                        temperature=self.temperature,
                        kl_weight=self.kl_weight,
                        kl_student_temperature=self.kl_student_temperature,
                        kl_teacher_temperature=self.kl_teacher_temperature,
                    ),
                    batch_size=batch_size,
                    hooks=[],
                )
            else:
                logger.info(
                    f"Using infoNCE_LateOn with Cartesian in-batch + hard negatives: batch_size={batch_size}, "
                    f"negatives_per_query={self.negatives_per_query}, "
                    f"matrix_shape=({batch_size}, {batch_size * (1 + self.negatives_per_query)}), "
                    f"temperature={self.temperature}"
                )
                return BatchwiseTrainer.C(
                    sampler=sampler,
                    lossfn=SoftmaxCrossEntropy.C(temperature=self.temperature),
                    batch_size=batch_size,
                    hooks=[],
                )

        else:
            if use_kl:
                logger.info(
                    f"Using infoNCE_LateOn + KL (pure listwise): batch_size={batch_size}, "
                    f"negatives_per_query={self.negatives_per_query}, passages_per_query={passages_per_query}, "
                    f"temperature={self.temperature}, kl_weight={self.kl_weight}, "
                    f"kl_student_temp={self.kl_student_temperature}, kl_teacher_temp={self.kl_teacher_temperature}"
                )
                lossfn = ListwiseInfoNCEKLLoss.C(
                    temperature=self.temperature,
                    kl_weight=self.kl_weight,
                    kl_student_temperature=self.kl_student_temperature,
                    kl_teacher_temperature=self.kl_teacher_temperature,
                    num_kl_docs=num_kl_docs,
                )
            else:
                logger.info(
                    f"Using infoNCE_LateOn without in-batch negatives (pure listwise): batch_size={batch_size}, "
                    f"negatives_per_query={self.negatives_per_query}, "
                    f"passages_per_query={passages_per_query}, "
                    f"temperature={self.temperature}"
                )
                lossfn = ListwiseSoftmaxCrossEntropy.C(temperature=self.temperature)

            return DistillationListwiseTrainer.C(
                sampler=sampler,
                lossfn=lossfn,
                batch_size=batch_size,
            )


RecipeUnion = Union[
    InfoNCELateOnRecipe,
    MixedbreadMSERecipe,
    MixedbreadPearsonRecipe,
    Colbertv2ListwiseRecipe,
    RankDistiLLMListwiseRecipe,
    MarginMSERecipe,
    PairwiseMSMarcoRecipe,
    InfoNCEMSMarcoRecipe,
]


# Legacy default values on CE_FineTuning / xpm_torch_Learner used for conflict detection
_LEGACY_DEFAULTS: Dict[str, Any] = {
    "learner.loss": "marginMSE",
    "pearson_eps": 1e-6,
    "subset_exclude": [],
    "negatives_per_query": 7,
    "infonce_temperature": 0.02,
    "in_batch_negatives": True,
    "sampled_inbatch_negs": None,
    "normalize_docs_per_batch": True,
}


def _check_legacy_conflicts(cfg: Any, recipe: BaseRecipe) -> None:
    """Validate that `cfg.recipe` does not conflict with explicitly overridden legacy top-level fields.

    Note: ``learner.loss`` may be inherited from a shared parent YAML (e.g. ``_common.yaml``),
    so ``cfg.recipe`` takes precedence over ``learner.loss`` with a warning rather than raising.
    """
    if cfg.learner.loss != _LEGACY_DEFAULTS["learner.loss"] and cfg.learner.loss != recipe.name:
        logger.warning(
            "[recipes] `cfg.recipe` (%r) overrides inherited/legacy `learner.loss` (%r).",
            recipe.name,
            cfg.learner.loss,
        )

    conflicts: List[str] = []
    for attr_name in (
        "pearson_eps",
        "subset_exclude",
        "negatives_per_query",
        "infonce_temperature",
        "in_batch_negatives",
        "sampled_inbatch_negs",
        "normalize_docs_per_batch",
    ):
        val = getattr(cfg, attr_name)
        default_val = _LEGACY_DEFAULTS[attr_name]
        if val != default_val:
            conflicts.append(
                f"legacy top-level '{attr_name}={val!r}' is set alongside 'cfg.recipe' ({recipe.name!r})"
            )

    if conflicts:
        raise ValueError(
            "Conflicting recipe configuration: cannot combine `cfg.recipe` with non-default legacy fields: "
            + "; ".join(conflicts)
            + ". Configure all recipe parameters inside `recipe:`."
        )


def resolve_recipe(cfg: Any) -> BaseRecipe:
    """Resolve `cfg` into a concrete, schema-validated :class:`BaseRecipe` subclass.

    Supports:
      1. Typed ``cfg.recipe`` (already a :class:`BaseRecipe` instance)
      2. Raw ``dict`` ``cfg.recipe`` (e.g. from ``grid_search.config_dicts`` switching recipes)
      3. Legacy ``cfg.learner.loss`` + top-level ``CE_FineTuning`` fields (backward compatibility)
    """
    raw_recipe = getattr(cfg, "recipe", None)
    if raw_recipe is not None:
        if isinstance(raw_recipe, BaseRecipe):
            recipe = raw_recipe
        elif isinstance(raw_recipe, dict):
            recipe = BaseRecipe.from_dict(raw_recipe)
        else:
            raise TypeError(
                f"cfg.recipe must be a BaseRecipe instance, dict, or None, got {type(raw_recipe).__name__}."
            )
        _check_legacy_conflicts(cfg, recipe)
        return recipe

    # Legacy fallback: construct the concrete BaseRecipe subclass from learner.loss + top-level fields
    loss_name = cfg.learner.loss
    if loss_name not in RECIPE_REGISTRY:
        raise ValueError(
            f"Unknown loss function: {loss_name}. Accepted values are: {sorted(RECIPE_REGISTRY.keys())}"
        )

    if loss_name == "infoNCE_LateOn":
        return InfoNCELateOnRecipe(
            subset_exclude=list(cfg.subset_exclude),
            normalize_docs_per_batch=cfg.normalize_docs_per_batch,
            negatives_per_query=cfg.negatives_per_query,
            temperature=cfg.infonce_temperature,
            in_batch_negatives=cfg.in_batch_negatives,
            sampled_inbatch_negs=cfg.sampled_inbatch_negs,
        )
    if loss_name == "MSE_mixedbread_large":
        return MixedbreadMSERecipe(subset_exclude=list(cfg.subset_exclude))
    if loss_name == "pearson_mixedbread_large":
        return MixedbreadPearsonRecipe(
            subset_exclude=list(cfg.subset_exclude),
            pearson_eps=cfg.pearson_eps,
        )
    if loss_name in (
        "BCE_Colbertv2Neg",
        "hingeLoss_Colbertv2Neg",
        "infoNCE_Colbertv2Neg",
        "infoNCE_RankDistiLLM",
    ):
        return Colbertv2ListwiseRecipe(
            name=loss_name,
            normalize_docs_per_batch=cfg.normalize_docs_per_batch,
        )
    if loss_name in ("distillRankNET", "ADR_MSE"):
        return RankDistiLLMListwiseRecipe(name=loss_name)
    if loss_name == "marginMSE":
        return MarginMSERecipe()
    if loss_name in ("bce", "hingeLoss"):
        return PairwiseMSMarcoRecipe(name=loss_name)
    if loss_name == "infoNCE":
        return InfoNCEMSMarcoRecipe(
            normalize_docs_per_batch=cfg.normalize_docs_per_batch
        )

    raise NotImplementedError(f"Loss function {loss_name} is not implemented yet.")


def resolve_recipe_name(cfg: Any) -> str:
    """Return the active recipe/loss name from `cfg.recipe` or legacy `cfg.learner.loss`."""
    raw_recipe = getattr(cfg, "recipe", None)
    if raw_recipe is not None:
        if isinstance(raw_recipe, BaseRecipe):
            return raw_recipe.name
        if isinstance(raw_recipe, dict) and "name" in raw_recipe:
            return str(raw_recipe["name"])
    return cfg.learner.loss
