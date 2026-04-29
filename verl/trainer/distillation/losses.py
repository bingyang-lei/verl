# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
from tensordict import TensorDict

from verl.base_config import BaseConfig
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric
from verl.workers.config import ActorConfig, DistillationConfig, DistillationLossConfig
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding

DistillationLossFn = Callable[
    [
        ActorConfig,  # actor_config
        DistillationConfig,  # distillation_config
        dict,  # model_output
        TensorDict,  # micro batch input
    ],
    tuple[torch.Tensor, dict[str, Any]],
]

_AGG_LOSS_GLOBAL_BATCH_INFO_KEYS = {"dp_size", "batch_num_tokens", "global_batch_size", "loss_scale_factor"}
TEACHER_FREE_DISTILLATION_LOSSES = {"target_ce"}


def is_distillation_enabled(config: Optional[DistillationConfig]) -> bool:
    """Check if distillation is enabled based on the provided configuration."""
    if config is None:
        return False
    return config.enabled


def _get_distillation_loss_mode(config: Any) -> Optional[str]:
    if config is None:
        return None
    loss_config = None
    if hasattr(config, "get"):
        loss_config = config.get("distillation_loss", None)
    if loss_config is None:
        loss_config = getattr(config, "distillation_loss", None)
    if loss_config is None:
        return None
    if hasattr(loss_config, "get"):
        return loss_config.get("loss_mode", None)
    return getattr(loss_config, "loss_mode", None)


def distillation_requires_teacher(config: Optional[DistillationConfig]) -> bool:
    """Return whether enabled distillation needs a separate teacher policy."""
    if not is_distillation_enabled(config):
        return False
    return _get_distillation_loss_mode(config) not in TEACHER_FREE_DISTILLATION_LOSSES


@dataclass
class DistillationLossSettings(BaseConfig):
    """
    Settings for a distillation loss function to be registered.

    Args:
        names (str | list[str]): Name(s) to register the distillation loss function under.
        use_topk (bool): Whether the loss function uses top-k log probabilities.
        use_estimator (bool): Whether the loss function uses single-sample KL estimators.
    """

    names: str | list[str] = field(default_factory=list)
    use_topk: bool = False
    use_estimator: bool = False
    requires_teacher: bool = True

    _mutable_fields = {"names"}

    def __post_init__(self):
        self.names = [self.names] if isinstance(self.names, str) else self.names
        if self.use_topk and self.use_estimator:
            raise ValueError(
                f"Expected at most one of use_estimator, use_topk, but got {self.use_estimator=}, {self.use_topk=}."
            )


DISTILLATION_LOSS_REGISTRY: dict[str, DistillationLossFn] = {}
DISTILLATION_SETTINGS_REGISTRY: dict[str, DistillationLossSettings] = {}


def register_distillation_loss(
    loss_settings: DistillationLossSettings,
) -> Callable[[DistillationLossFn], DistillationLossFn]:
    """Register a distillation loss function with the given name."""

    def decorator(func: DistillationLossFn) -> DistillationLossFn:
        for name in loss_settings.names:
            if name in DISTILLATION_LOSS_REGISTRY:
                raise ValueError(f"Distillation loss function with name '{name}' is already registered.")
            DISTILLATION_LOSS_REGISTRY[name] = func
            DISTILLATION_SETTINGS_REGISTRY[name] = loss_settings
        return func

    return decorator


def get_distillation_loss_fn(loss_name: str) -> DistillationLossFn:
    """Get the distillation loss function with a given name."""
    if loss_name not in DISTILLATION_LOSS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_LOSS_REGISTRY.keys())}"
        )
    return DISTILLATION_LOSS_REGISTRY[loss_name]


def get_distillation_loss_settings(loss_name: str) -> DistillationLossSettings:
    """Get the distillation loss settings with a given name."""
    if loss_name not in DISTILLATION_SETTINGS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_SETTINGS_REGISTRY.keys())}"
        )
    return DISTILLATION_SETTINGS_REGISTRY[loss_name]


def _padded_response_mask(response_mask: torch.Tensor) -> torch.Tensor:
    if response_mask.is_nested:
        return response_mask.bool().to_padded_tensor(False)
    return response_mask.bool()


def get_effective_distillation_response_mask(data: TensorDict, model_output: Optional[dict] = None) -> torch.Tensor:
    response_mask = _padded_response_mask(data["response_mask"])
    if model_output is None or "opd_loss_mask" not in model_output:
        return response_mask

    opd_loss_mask = no_padding_2_padding(model_output["opd_loss_mask"], data).bool()
    if opd_loss_mask.shape != response_mask.shape:
        raise ValueError(
            f"OPD loss mask shape {tuple(opd_loss_mask.shape)} does not match "
            f"response mask shape {tuple(response_mask.shape)}."
        )
    return response_mask & opd_loss_mask


def compute_distillation_loss_range(
    distillation_losses: torch.Tensor, response_mask: torch.Tensor
) -> dict[str, Metric]:
    """Compute min and max distillation loss over valid response tokens."""
    distillation_losses_response = distillation_losses[response_mask.bool()]
    if distillation_losses_response.numel() == 0:
        zero = distillation_losses.detach().new_tensor(0.0)
        return {
            "distillation/loss_min": Metric(AggregationType.MIN, zero),
            "distillation/loss_max": Metric(AggregationType.MAX, zero),
        }
    return {
        "distillation/loss_min": Metric(AggregationType.MIN, distillation_losses_response.min()),
        "distillation/loss_max": Metric(AggregationType.MAX, distillation_losses_response.max()),
    }


def compute_opd_distillation_metrics(
    *,
    model_output: dict,
    response_mask: torch.Tensor,
    effective_response_mask: torch.Tensor,
) -> dict[str, Metric]:
    metrics: dict[str, Metric] = {}
    if "opd_loss_mask" not in model_output:
        return metrics
    response_token_count = response_mask.sum().to(torch.float32)
    effective_token_count = effective_response_mask.sum().to(torch.float32)
    metrics["distillation/opd_effective_token_count"] = Metric(AggregationType.SUM, effective_token_count)
    if response_token_count.item() > 0:
        metrics["distillation/opd_effective_token_ratio"] = Metric(
            AggregationType.MEAN, effective_token_count / response_token_count
        )
    else:
        metrics["distillation/opd_effective_token_ratio"] = Metric(
            AggregationType.MEAN, response_token_count.new_tensor(0.0)
        )

    response_sample_mask = response_mask.sum(dim=-1) > 0
    skipped_sample_mask = response_sample_mask & (effective_response_mask.sum(dim=-1) == 0)
    if response_sample_mask.any():
        skipped_ratio = skipped_sample_mask.float().sum() / response_sample_mask.float().sum()
    else:
        skipped_ratio = response_token_count.new_tensor(0.0)
    metrics["distillation/opd_skipped_sample_ratio"] = Metric(AggregationType.MEAN, skipped_ratio)

    sum_metric_keys = {
        "opd_valid_anchor_count": "distillation/opd_valid_anchor_count",
        "opd_skipped_sample_count": "distillation/opd_skipped_sample_count",
        "opd_empty_reject_sample_count": "distillation/opd_empty_reject_sample_count",
        "opd_total_reject_count": "distillation/opd_total_reject_count",
        "opd_sample_count": "distillation/opd_sample_count",
        "opd_target_token_count": "distillation/opd_target_token_count",
        "opd_rejected_draft_token_count": "distillation/opd_rejected_draft_token_count",
    }
    for source_key, metric_key in sum_metric_keys.items():
        value = model_output.get(source_key)
        if value is not None:
            metrics[metric_key] = Metric(AggregationType.SUM, value)
    return metrics


def get_rejected_draft_distillation_stream(
    model_output: dict,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    mask = model_output.get("opd_rejected_draft_loss_mask")
    if mask is None:
        return None

    student_log_probs = model_output.get("opd_rejected_draft_student_log_probs")
    teacher_log_probs = model_output.get("opd_rejected_draft_teacher_log_probs")
    if student_log_probs is None or teacher_log_probs is None:
        raise RuntimeError(
            "Rejected DFLASH draft loss mask is present, but student or teacher logprobs are missing."
        )

    def flatten_nested(tensor: torch.Tensor) -> torch.Tensor:
        if getattr(tensor, "is_nested", False):
            return tensor.values()
        return tensor

    mask = flatten_nested(mask).bool()
    student_log_probs = flatten_nested(student_log_probs)
    teacher_log_probs = flatten_nested(teacher_log_probs)
    if student_log_probs.shape != teacher_log_probs.shape or student_log_probs.shape != mask.shape:
        raise ValueError(
            "Rejected DFLASH draft stream shape mismatch: "
            f"student={tuple(student_log_probs.shape)}, teacher={tuple(teacher_log_probs.shape)}, "
            f"mask={tuple(mask.shape)}."
        )
    if not bool(mask.any()):
        return None
    return student_log_probs, teacher_log_probs, mask


def compute_topk_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    data: TensorDict,
    student_logits: torch.Tensor,
    data_format: str,
) -> torch.Tensor:
    """Compute the topk loss in logit processor.

    Returns:
    - distillation_losses: (bsz, seqlen/cp_size)
    - student_mass: (bsz, seqlen/cp_size)
    - teacher_mass: (bsz, seqlen/cp_size)
    """
    match config.strategy:
        # VeOmni uses FSDP2 internally, so its loss computation is identical to FSDP.
        case "fsdp" | "veomni":
            import verl.trainer.distillation.fsdp.losses as fsdp_losses

            distillation_loss_fn = fsdp_losses.compute_forward_kl_topk
        case "megatron":
            import verl.trainer.distillation.megatron.losses as megatron_losses

            distillation_loss_fn = megatron_losses.compute_forward_kl_topk
        case _:
            raise NotImplementedError(f"Unsupported strategy: {config.strategy=}")

    outputs = distillation_loss_fn(
        student_logits=student_logits,
        teacher_topk_log_probs=data["teacher_logprobs"],
        teacher_topk_ids=data["teacher_ids"],
        config=distillation_config,
        data_format=data_format,
    )

    expected_shape = student_logits.shape[:2]
    for k, v in outputs.items():
        assert v.shape == expected_shape, f"Expected shape {expected_shape}, but got {v.shape} for {k=}."

    return outputs


def distillation_ppo_loss(
    config: ActorConfig,
    distillation_config: Optional[DistillationConfig],
    model_output: dict = None,
    data: TensorDict = None,
    dp_group=None,
    student_logits: torch.Tensor = None,
    data_format: str = "thd",
):
    """Loss function used both for logit processor and final policy loss.
    - student_logits is not None, compute the topk loss in logit processor.
    - student_logits is None, compute final policy loss.

    [split sequence across sp/cp groups]
                   |
    [model forward and output logits: (bsz, seqlen/cp_size, vocab_size/tp_size)]
                   |
    [logits processor compute topk loss: (bsz, seqlen/cp_size)]
                   |
    [all gather topk loss across sp/cp groups: (bsz, seqlen)]
                   |
    [combine topk loss with policy loss]

    Args:
        config: Actor configuration.
        distillation_config: Distillation configuration.
        model_output: Model output, including log_probs, entropy.
        data: Micro input batch, contains
          - teacher_logprobs: (bsz, seqlen, topk)
          - teacher_ids: (bsz, seqlen, topk)
        student_logits: (bsz, seqlen/cp_size, vocab_size/tp_size).
        data_format: "thd" or "bshd", models not support THD format, e.g GPT-OSS, Qwen3.5

    Returns:
    - student_logits is not None, return the topk loss tensor (bsz, seqlen/cp_size).
    - student_logits is None, return the final policy loss scalar and metrics.
    """

    # Called as logits processor
    if student_logits is not None:
        if model_output is not None and get_rejected_draft_distillation_stream(model_output) is not None:
            raise NotImplementedError(
                "DFLASH rejected draft token training is not supported with forward_kl_topk."
            )
        return compute_topk_loss(config, distillation_config, data, student_logits, data_format)

    # Called as final policy loss
    distillation_loss_config = distillation_config.distillation_loss
    config.global_batch_info["dp_size"] = tu.get_non_tensor_data(data=data, key="dp_size", default=1)
    config.global_batch_info["batch_num_tokens"] = tu.get_non_tensor_data(
        data=data, key="batch_num_tokens", default=None
    )
    config.global_batch_info["global_batch_size"] = tu.get_non_tensor_data(
        data=data, key="global_batch_size", default=None
    )
    config.global_batch_info["loss_scale_factor"] = getattr(config, "loss_scale_factor", None)
    config.global_batch_info["target_ce_batch_num_tokens"] = tu.get_non_tensor_data(
        data=data, key="target_ce_batch_num_tokens", default=None
    )
    distill_loss, distill_metrics = distillation_loss(config, distillation_config, model_output, data, dp_group=dp_group)
    if not distillation_loss_config.use_task_rewards:
        if distillation_loss_config.loss_mode != "target_ce":
            distill_metrics["distillation/loss"] = Metric(value=distill_loss, aggregation=AggregationType.SUM)
        return distill_loss, distill_metrics

    policy_loss, policy_metrics = ppo_loss(config, model_output, data, dp_group)

    # Combine distillation with policy loss
    policy_metrics.update(distill_metrics)
    distillation_loss_coef = (
        distillation_loss_config.distillation_loss_coef if distillation_loss_config.use_task_rewards else 1.0
    )
    policy_loss += distill_loss * distillation_loss_coef
    if distillation_loss_config.loss_mode != "target_ce":
        policy_metrics["distillation/loss"] = Metric(value=distill_loss, aggregation=AggregationType.SUM)

    return policy_loss, policy_metrics


def _scalar_like(value: Any, like: torch.Tensor) -> torch.Tensor:
    value = tu.unwrap_non_tensor_data(value)
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=like.device, dtype=like.dtype)
    return like.new_tensor(float(value))


def _agg_loss_global_batch_info(config: ActorConfig) -> dict[str, Any]:
    global_batch_info = getattr(config, "global_batch_info", {}) or {}
    return {key: value for key, value in global_batch_info.items() if key in _AGG_LOSS_GLOBAL_BATCH_INFO_KEYS}


def _all_reduce_sum_detached(value: torch.Tensor, dp_group=None) -> tuple[torch.Tensor, int]:
    result = value.detach().clone()
    dp_size = 1
    if dp_group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(result, op=torch.distributed.ReduceOp.SUM, group=dp_group)
        dp_size = torch.distributed.get_world_size(group=dp_group)
    return result, dp_size


def _output_scalar(model_output: dict, key: str, like: torch.Tensor) -> torch.Tensor:
    value = model_output.get(key)
    if value is None:
        return like.new_tensor(0.0)
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=like.device, dtype=like.dtype)
    return like.new_tensor(float(value))


def _aggregate_target_ce_loss(
    *,
    distillation_losses: torch.Tensor,
    effective_response_mask: torch.Tensor,
    model_output: dict,
    global_batch_info: dict[str, Any],
    dp_group=None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    mask = effective_response_mask.to(device=distillation_losses.device, dtype=distillation_losses.dtype)
    local_token_count = mask.sum()
    local_loss_sum = (distillation_losses * mask).sum()
    configured_global_token_count = global_batch_info.get("target_ce_batch_num_tokens")
    if configured_global_token_count is None:
        global_token_count, dp_size = _all_reduce_sum_detached(local_token_count, dp_group=dp_group)
    else:
        global_token_count = _scalar_like(configured_global_token_count, local_token_count)
        dp_size_value = tu.unwrap_non_tensor_data(global_batch_info.get("dp_size", 1) or 1)
        if isinstance(dp_size_value, torch.Tensor):
            dp_size_value = dp_size_value.detach().item()
        dp_size = int(dp_size_value)

    if global_token_count.item() <= 0:
        target_ce_loss = local_loss_sum * 0.0
        global_ce_loss = local_loss_sum.detach().new_tensor(0.0)
    else:
        target_ce_loss = local_loss_sum / global_token_count * dp_size
        global_loss_sum, _ = _all_reduce_sum_detached(local_loss_sum, dp_group=dp_group)
        global_ce_loss = global_loss_sum / global_token_count

    local_anchor_count = _output_scalar(model_output, "opd_anchor_count", distillation_losses)
    if local_anchor_count.item() == 0:
        local_anchor_count = _output_scalar(model_output, "opd_valid_anchor_count", distillation_losses)
    local_skipped_anchor_count = _output_scalar(model_output, "opd_skipped_anchor_count", distillation_losses)
    global_anchor_count, _ = _all_reduce_sum_detached(local_anchor_count, dp_group=dp_group)
    global_skipped_anchor_count, _ = _all_reduce_sum_detached(local_skipped_anchor_count, dp_group=dp_group)

    metrics = {
        "ce/loss": Metric(AggregationType.SUM, global_ce_loss),
        "ce/token_count": Metric(AggregationType.MEAN, global_token_count),
        "ce/anchor_count": Metric(AggregationType.SUM, global_anchor_count),
        "ce/skipped_anchor_count": Metric(AggregationType.SUM, global_skipped_anchor_count),
    }
    return target_ce_loss, metrics


def distillation_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
    dp_group=None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics.

    Returns:
    - distillation_loss: Aggregated distillation loss scalar.
    - distillation_metrics: Dictionary of metrics.
    """
    assert distillation_config is not None
    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    rejected_draft_stream = get_rejected_draft_distillation_stream(model_output)
    if rejected_draft_stream is not None and loss_config.loss_mode == "forward_kl_topk":
        raise NotImplementedError("DFLASH rejected draft token training is not supported with forward_kl_topk.")
    if rejected_draft_stream is not None and loss_config.use_policy_gradient:
        raise NotImplementedError(
            "DFLASH rejected draft token training is not supported when use_policy_gradient=True."
        )
    distillation_loss_fn = get_distillation_loss_fn(loss_config.loss_mode)
    distillation_losses, distillation_metrics = distillation_loss_fn(
        config=config,
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
    )
    response_mask = _padded_response_mask(data["response_mask"])
    effective_response_mask = get_effective_distillation_response_mask(data=data, model_output=model_output)
    if loss_config.loss_mode == "target_ce":
        target_ce_loss, target_ce_metrics = _aggregate_target_ce_loss(
            distillation_losses=distillation_losses,
            effective_response_mask=effective_response_mask,
            model_output=model_output,
            global_batch_info=getattr(config, "global_batch_info", {}) or {},
            dp_group=dp_group,
        )
        distillation_metrics.update(target_ce_metrics)
        return target_ce_loss, distillation_metrics
    loss_agg_mode = config.loss_agg_mode

    distillation_metrics.update(
        compute_distillation_loss_range(
            distillation_losses=distillation_losses, response_mask=effective_response_mask
        )
    )
    distillation_metrics.update(
        compute_opd_distillation_metrics(
            model_output=model_output,
            response_mask=response_mask,
            effective_response_mask=effective_response_mask,
        )
    )
    if loss_config.loss_max_clamp is not None:
        valid_losses = distillation_losses[effective_response_mask.bool()]
        if valid_losses.numel() > 0:
            clamp_fraction = (valid_losses.abs() >= loss_config.loss_max_clamp).float().mean()
        else:
            clamp_fraction = distillation_losses.detach().new_tensor(0.0)
        distillation_metrics["distillation/loss_clamp_fraction"] = Metric(
            AggregationType.MEAN, clamp_fraction
        )
        # clamping min is for k1 loss which can be negative
        distillation_losses = distillation_losses.clamp(min=-loss_config.loss_max_clamp, max=loss_config.loss_max_clamp)

    rejected_draft_losses = None
    rejected_draft_mask = None
    if rejected_draft_stream is not None:
        rejected_student_log_probs, rejected_teacher_log_probs, rejected_draft_mask = rejected_draft_stream
        rejected_draft_losses = kl_penalty(
            logprob=rejected_student_log_probs,
            ref_logprob=rejected_teacher_log_probs,
            kl_penalty=loss_config.loss_mode,
        )
        if loss_config.loss_max_clamp is not None:
            rejected_draft_losses = rejected_draft_losses.clamp(
                min=-loss_config.loss_max_clamp,
                max=loss_config.loss_max_clamp,
            )
        rejected_valid_losses = rejected_draft_losses[rejected_draft_mask]
        distillation_metrics["distillation/rejected_draft_token_count"] = Metric(
            AggregationType.SUM, rejected_draft_mask.sum().to(torch.float32)
        )
        distillation_metrics["distillation/rejected_draft_loss"] = Metric(
            AggregationType.MEAN, rejected_valid_losses.mean()
        )

    if not bool(effective_response_mask.any()) and rejected_draft_losses is None:
        if "log_probs" in model_output:
            zero_loss = no_padding_2_padding(model_output["log_probs"], data).sum() * 0.0
        else:
            zero_loss = distillation_losses.sum() * 0.0
        return zero_loss, distillation_metrics

    if loss_config.use_policy_gradient:
        # Use negative distillation loss as reward, as done by https://thinkingmachines.ai/blog/on-policy-distillation/.
        policy_loss_fn = get_policy_loss_fn(loss_config.policy_loss_mode)
        for k, v in _agg_loss_global_batch_info(config).items():
            loss_config.global_batch_info[k] = v
        log_prob = no_padding_2_padding(model_output["log_probs"], data)
        old_log_prob = data["old_log_probs"]
        if old_log_prob.is_nested:
            old_log_prob = data["old_log_probs"].to_padded_tensor(0.0)
        rollout_is_weights = data.get("rollout_is_weights", None)
        distillation_loss, pg_metrics = policy_loss_fn(
            old_log_prob=old_log_prob,
            log_prob=log_prob,
            advantages=-distillation_losses.detach(),
            response_mask=effective_response_mask,
            loss_agg_mode=loss_agg_mode,
            config=loss_config,
            rollout_is_weights=rollout_is_weights,
        )
        pg_metrics = {f"distillation/{k[len('actor/') :]}": v for k, v in pg_metrics.items()}
        distillation_metrics.update(pg_metrics)
    else:
        # Directly backpropagate distillation loss as a supervised loss, as in https://arxiv.org/abs/2306.13649.
        if rejected_draft_losses is None:
            distillation_loss = agg_loss(
                loss_mat=distillation_losses,
                loss_mask=effective_response_mask,
                loss_agg_mode=loss_agg_mode,
                **_agg_loss_global_batch_info(config),
            )
        else:
            response_weight = float(getattr(loss_config, "response_stream_weight", 1.0))
            rejected_weight = float(getattr(loss_config, "rejected_draft_stream_weight", 1.0))
            global_batch_info = getattr(config, "global_batch_info", {}) or {}
            response_count = effective_response_mask.sum().to(dtype=distillation_losses.dtype)
            rejected_count = rejected_draft_mask.sum().to(dtype=distillation_losses.dtype)
            response_sum = (distillation_losses * effective_response_mask).sum()
            rejected_sum = (rejected_draft_losses * rejected_draft_mask).sum()
            global_response_count = global_batch_info.get("batch_num_tokens")
            if global_response_count is None:
                global_response_count = response_count
            global_rejected_count = global_batch_info.get("opd_rejected_draft_batch_num_tokens")
            if global_rejected_count is None:
                global_rejected_count = rejected_count
            denom = (
                response_weight * _scalar_like(global_response_count, response_count)
                + rejected_weight * _scalar_like(global_rejected_count, rejected_count)
            )
            if denom.item() <= 0:
                distillation_loss = (response_sum + rejected_sum) * 0.0
            else:
                distillation_loss = (response_weight * response_sum + rejected_weight * rejected_sum) / denom
                distillation_loss = distillation_loss * _scalar_like(
                    global_batch_info.get("dp_size", 1), distillation_loss
                )
            distillation_metrics["distillation/combined_token_count"] = Metric(
                AggregationType.SUM, response_count.detach() + rejected_count.detach()
            )

    return distillation_loss, distillation_metrics


@register_distillation_loss(
    DistillationLossSettings(names=["target_ce"], requires_teacher=False)
)  # type: ignore[arg-type]
def compute_target_ce_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute teacher-free CE over the DFLASH-selected rollout target tokens."""
    student_log_probs = no_padding_2_padding(model_output["log_probs"], data)
    response_mask_bool = get_effective_distillation_response_mask(data=data, model_output=model_output)
    if student_log_probs.shape != response_mask_bool.shape:
        raise ValueError(
            f"target_ce log_probs shape {tuple(student_log_probs.shape)} does not match "
            f"CE mask shape {tuple(response_mask_bool.shape)}."
        )
    return -student_log_probs, {}


@register_distillation_loss(DistillationLossSettings(names=["forward_kl_topk"], use_topk=True))  # type: ignore[arg-type]
def compute_forward_kl_topk(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute forward KL distillation loss and related metrics using top-k log probabilities.

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    # topk loss has been computed in logits processor
    distillation_losses = no_padding_2_padding(model_output["distillation_losses"], data)
    student_mass = no_padding_2_padding(model_output["student_mass"], data)
    teacher_mass = no_padding_2_padding(model_output["teacher_mass"], data)
    response_mask_bool = get_effective_distillation_response_mask(data=data, model_output=model_output)
    assert distillation_losses.shape == student_mass.shape == teacher_mass.shape == response_mask_bool.shape

    # Log amount of mass in the top-k log probabilities for both student and teacher.
    student_mass = student_mass[response_mask_bool]
    teacher_mass = teacher_mass[response_mask_bool]
    if student_mass.numel() == 0:
        zero = distillation_losses.detach().new_tensor(0.0)
        distillation_metrics = {
            "distillation/student_mass": zero.item(),
            "distillation/student_mass_min": Metric(AggregationType.MIN, zero),
            "distillation/student_mass_max": Metric(AggregationType.MAX, zero),
            "distillation/teacher_mass": zero.item(),
            "distillation/teacher_mass_min": Metric(AggregationType.MIN, zero),
            "distillation/teacher_mass_max": Metric(AggregationType.MAX, zero),
        }
        return distillation_losses, distillation_metrics
    distillation_metrics = {
        "distillation/student_mass": student_mass.mean().item(),
        "distillation/student_mass_min": Metric(AggregationType.MIN, student_mass.min()),
        "distillation/student_mass_max": Metric(AggregationType.MAX, student_mass.max()),
        "distillation/teacher_mass": teacher_mass.mean().item(),
        "distillation/teacher_mass_min": Metric(AggregationType.MIN, teacher_mass.min()),
        "distillation/teacher_mass_max": Metric(AggregationType.MAX, teacher_mass.max()),
    }

    # Due to use of top-k, student and teacher distributions don't sum to 1 -> divergences can be negative.
    distillation_losses = distillation_losses.clamp_min(0.0)

    return distillation_losses, distillation_metrics


@register_distillation_loss(
    DistillationLossSettings(names=["kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3"], use_estimator=True)
)  # type: ignore[arg-type]
def compute_distillation_loss_reverse_kl_estimator(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics using single-sample KL estimators.

    Uses the kl_penalty function from core_algos which supports various KL divergence
    estimators: "kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3".

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    student_log_probs = no_padding_2_padding(model_output["log_probs"], data)
    teacher_log_probs = no_padding_2_padding(data["teacher_logprobs"], data).squeeze(-1)
    response_mask_bool = get_effective_distillation_response_mask(data=data, model_output=model_output)
    assert teacher_log_probs.shape == student_log_probs.shape == response_mask_bool.shape

    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    distillation_losses = kl_penalty(
        logprob=student_log_probs, ref_logprob=teacher_log_probs, kl_penalty=loss_config.loss_mode
    )
    # Since k1 can be negative, log the mean absolute loss.
    if response_mask_bool.any():
        abs_loss = distillation_losses[response_mask_bool].abs().mean()
    else:
        abs_loss = distillation_losses.detach().new_tensor(0.0)
    metrics = {
        "distillation/abs_loss": Metric(AggregationType.MEAN, abs_loss),
    }
    return distillation_losses, metrics
