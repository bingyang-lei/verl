# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
from __future__ import annotations

import copy
import logging
import os
from contextlib import nullcontext
from typing import Any, Callable, Optional, cast

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask

    FLEX_ATTENTION_AVAILABLE = True
except ImportError:
    BlockMask = None
    create_block_mask = None
    FLEX_ATTENTION_AVAILABLE = False


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> list[int]:
    if num_draft_layers == 1:
        return [num_target_layers // 2]
    start = 1
    end = num_target_layers - 3
    span = end - start
    return [int(round(start + (i * span) / (num_draft_layers - 1))) for i in range(num_draft_layers)]


def resolve_target_layer_ids(main_model: PreTrainedModel, draft_model: PreTrainedModel) -> list[int]:
    if hasattr(draft_model, "target_layer_ids") and getattr(draft_model, "target_layer_ids") is not None:
        return [int(layer_id) for layer_id in getattr(draft_model, "target_layer_ids")]

    draft_config = getattr(draft_model, "config", None)
    dflash_config = getattr(draft_config, "dflash_config", None) if draft_config is not None else None
    if isinstance(dflash_config, dict) and dflash_config.get("target_layer_ids") is not None:
        return [int(layer_id) for layer_id in dflash_config["target_layer_ids"]]

    num_target_layers = int(getattr(main_model.config, "num_hidden_layers"))
    num_draft_layers = int(getattr(draft_model.config, "num_hidden_layers"))
    return build_target_layer_ids(num_target_layers=num_target_layers, num_draft_layers=num_draft_layers)


def create_dflash_sdpa_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    seq_len: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    batch_size, num_blocks = anchor_positions.shape
    q_len = num_blocks * block_size
    kv_len = seq_len + q_len

    q_indices = torch.arange(q_len, device=device).view(1, 1, -1, 1)
    kv_indices = torch.arange(kv_len, device=device).view(1, 1, 1, -1)
    q_block_ids = q_indices // block_size

    anchor_expanded = anchor_positions.view(batch_size, 1, num_blocks, 1).repeat_interleave(block_size, dim=2)
    mask_context = (kv_indices < seq_len) & (kv_indices < anchor_expanded)

    is_draft = kv_indices >= seq_len
    kv_block_ids = (kv_indices - seq_len) // block_size
    mask_draft = is_draft & (q_block_ids == kv_block_ids)

    valid_block = block_keep_mask.view(batch_size, 1, num_blocks, 1).repeat_interleave(block_size, dim=2)
    return (mask_context | mask_draft) & valid_block


def create_dflash_block_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    seq_len: int,
    block_size: int,
    device: torch.device,
) -> BlockMask:
    if not FLEX_ATTENTION_AVAILABLE or create_block_mask is None:
        raise RuntimeError("flex_attention is not available for DFLASH block mask construction.")

    batch_size, num_blocks = anchor_positions.shape
    q_len = num_blocks * block_size
    kv_len = seq_len + q_len

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        safe_q_block_id = q_block_id.clamp(max=num_blocks - 1)
        anchor_pos = anchor_positions[b, safe_q_block_id]

        is_context = kv_idx < seq_len
        mask_context = is_context & (kv_idx < anchor_pos)

        is_draft = kv_idx >= seq_len
        kv_block_id = (kv_idx - seq_len) // block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)

        is_valid_block = block_keep_mask[b, safe_q_block_id]
        in_bounds = q_block_id < num_blocks
        return (mask_context | mask_draft) & is_valid_block & in_bounds

    return create_block_mask(
        dflash_mask_mod, B=batch_size, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=device
    )


class ComposedDFlashStudentForCausalLM(PreTrainedModel):
    """Train-only composed model: frozen target model + trainable DFLASH draft."""

    config_class = PretrainedConfig
    base_model_prefix = "main_model"
    supports_gradient_checkpointing = True

    @staticmethod
    def _normalize_wrapper_attn_implementation(config: PretrainedConfig) -> PretrainedConfig:
        """Force wrapper-level attention impl to eager for HF init checks.

        The composed student wrapper itself has no native attention blocks, but the
        inherited PreTrainedModel init path still validates attn implementation and
        rejects flash_attention_2 for unknown architectures.
        """
        wrapper_config = copy.deepcopy(config)
        for attr_name in ("_attn_implementation", "_attn_implementation_internal", "attn_implementation"):
            if hasattr(wrapper_config, attr_name):
                setattr(wrapper_config, attr_name, "eager")
        return wrapper_config

    def __init__(
        self,
        config: PretrainedConfig,
        main_model: PreTrainedModel,
        draft_model: PreTrainedModel,
    ):
        super().__init__(self._normalize_wrapper_attn_implementation(config))
        self.main_model = main_model
        self.draft_model = draft_model
        self.target_layer_ids = resolve_target_layer_ids(main_model=main_model, draft_model=draft_model)
        self.freeze_main_model()

    def freeze_main_model(self) -> None:
        for param in self.main_model.parameters():
            param.requires_grad = False
        self.main_model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep the frozen teacher in eval mode even while training the draft module.
        self.main_model.eval()
        return self

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing for wrapped submodules."""
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        kwargs = gradient_checkpointing_kwargs or {}
        for module in (self.main_model, self.draft_model):
            if hasattr(module, "gradient_checkpointing_enable"):
                module.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing for wrapped submodules."""
        super().gradient_checkpointing_disable()
        for module in (self.main_model, self.draft_model):
            if hasattr(module, "gradient_checkpointing_disable"):
                module.gradient_checkpointing_disable()

    def _set_gradient_checkpointing(
        self,
        enable: bool = True,
        gradient_checkpointing_func: Optional[Callable[..., Any]] = None,
    ):
        """HF hook for toggling gradient checkpointing support."""
        setattr(self, "gradient_checkpointing", enable)
        if hasattr(self, "config"):
            setattr(self.config, "gradient_checkpointing", enable)

        for child in (self.main_model, self.draft_model):
            if hasattr(child, "_set_gradient_checkpointing"):
                try:
                    if gradient_checkpointing_func is None:
                        child._set_gradient_checkpointing(enable=enable)
                    else:
                        child._set_gradient_checkpointing(
                            enable=enable,
                            gradient_checkpointing_func=gradient_checkpointing_func,
                        )
                except TypeError:
                    # Compatibility for older HF-style signatures used by some remote-code models.
                    child._set_gradient_checkpointing(enable)
            else:
                setattr(child, "gradient_checkpointing", enable)
                if hasattr(child, "config"):
                    setattr(child.config, "gradient_checkpointing", enable)

    def get_input_embeddings(self):
        return self.main_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.main_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.main_model.get_output_embeddings()

    def set_output_embeddings(self, value):
        self.main_model.set_output_embeddings(value)

    def _extract_target_hidden(self, hidden_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        selected_states = []
        for layer_id in self.target_layer_ids:
            hidden_index = int(layer_id) + 1
            if hidden_index >= len(hidden_states):
                raise ValueError(
                    f"target_layer_id={layer_id} out of range for hidden_states size={len(hidden_states)}"
                )
            selected_states.append(hidden_states[hidden_index])
        return torch.cat(selected_states, dim=-1)

    def _resolve_position_ids(
        self,
        noise_embedding: torch.Tensor,
        position_ids: Optional[torch.LongTensor],
    ) -> torch.LongTensor:
        if position_ids is not None:
            return position_ids
        batch_size, seq_len = noise_embedding.shape[:2]
        position_ids_tensor = (
            torch.arange(seq_len, device=noise_embedding.device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        )
        return cast(torch.LongTensor, position_ids_tensor)

    def _get_mask_token_id(self) -> int:
        mask_token_id = getattr(self.draft_model, "mask_token_id", None)
        if mask_token_id is None:
            draft_config = getattr(self.draft_model, "config", None)
            dflash_config = getattr(draft_config, "dflash_config", None) if draft_config is not None else None
            if isinstance(dflash_config, dict):
                mask_token_id = dflash_config.get("mask_token_id")
        if mask_token_id is None:
            raise ValueError(
                "DFLASH OPD requires draft_model.mask_token_id or config.dflash_config['mask_token_id']."
            )
        return int(mask_token_id)

    def _get_block_size(self) -> int:
        block_size = getattr(self.draft_model, "block_size", None)
        if block_size is None:
            block_size = getattr(getattr(self.draft_model, "config", None), "block_size", None)
        if block_size is None:
            raise ValueError("DFLASH OPD requires draft_model.block_size or draft_model.config.block_size.")
        return int(block_size)

    def _draft_sdpa_context(self):
        if torch.cuda.is_available():
            return torch.backends.cuda.sdp_kernel(
                enable_flash=True,
                enable_math=True,
                enable_mem_efficient=True,
                enable_cudnn=False,
            )
        return nullcontext()

    def _create_position_ids_for_anchors(self, anchor_positions: torch.Tensor, block_size: int) -> torch.Tensor:
        batch_size, num_blocks = anchor_positions.shape
        device = anchor_positions.device
        offsets = torch.arange(block_size, device=device).view(1, 1, -1)
        pos_ids = anchor_positions.unsqueeze(-1) + offsets
        return pos_ids.view(batch_size, -1)

    def _create_noise_embedding_for_anchors(
        self,
        input_ids: torch.LongTensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        mask_token_id = self._get_mask_token_id()
        num_blocks = anchor_positions.shape[1]

        noise_ids = torch.full(
            (batch_size, num_blocks * block_size),
            mask_token_id,
            dtype=torch.long,
            device=device,
        )
        block_starts = torch.arange(num_blocks, device=device) * block_size
        block_starts = block_starts.unsqueeze(0).expand(batch_size, -1)

        safe_anchor_positions = anchor_positions.clamp(0, seq_len - 1)
        anchor_tokens = torch.gather(input_ids, 1, safe_anchor_positions)
        batch_indices = torch.arange(batch_size, device=device).unsqueeze(1).expand(batch_size, num_blocks)
        noise_ids[batch_indices, block_starts] = torch.where(
            block_keep_mask,
            anchor_tokens,
            torch.tensor(mask_token_id, dtype=torch.long, device=device),
        )
        return self.get_input_embeddings()(noise_ids)

    def _build_opd_anchor_plan(
        self,
        *,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        prompt_lengths: torch.LongTensor,
        response_lengths: torch.LongTensor,
        reject_token_indices: torch.LongTensor,
        draft_block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        all_anchors: list[list[int]] = []
        all_segment_lens: list[list[int]] = []
        all_row_starts: list[list[int]] = []
        max_blocks = 0
        empty_reject_sample_count = 0
        skipped_sample_count = 0
        total_reject_count = 0
        for batch_idx in range(batch_size):
            prompt_len = int(prompt_lengths[batch_idx].item())
            response_len = int(response_lengths[batch_idx].item())
            if response_len <= 0:
                anchors_resp: list[int] = []
                boundaries_resp: list[int] = []
            else:
                raw_rejects = reject_token_indices[batch_idx]
                rejects = sorted(
                    {
                        int(idx.item())
                        for idx in raw_rejects
                        if int(idx.item()) >= 0 and int(idx.item()) < response_len
                    }
                )
                total_reject_count += len(rejects)
                if len(rejects) == 0:
                    empty_reject_sample_count += 1
                    anchors_resp = []
                    boundaries_resp = []
                elif rejects[-1] < response_len - 1:
                    rejects.append(response_len - 1)
                    anchors_resp = [-1] + rejects
                    boundaries_resp = rejects
                else:
                    anchors_resp = [-1] + rejects
                    boundaries_resp = rejects

            sample_anchors: list[int] = []
            sample_segment_lens: list[int] = []
            sample_row_starts: list[int] = []
            for anchor_resp, boundary_resp in zip(anchors_resp, boundaries_resp, strict=False):
                full_anchor = prompt_len - 1 if anchor_resp < 0 else prompt_len + anchor_resp
                segment_len = boundary_resp - anchor_resp
                if segment_len <= 0:
                    continue
                segment_len = min(segment_len, draft_block_size - 1)
                if full_anchor < 0 or full_anchor >= seq_len - 1:
                    continue
                sample_anchors.append(full_anchor)
                sample_segment_lens.append(segment_len)
                sample_row_starts.append(full_anchor)

            if response_len > 0 and len(sample_anchors) == 0:
                skipped_sample_count += 1
            all_anchors.append(sample_anchors)
            all_segment_lens.append(sample_segment_lens)
            all_row_starts.append(sample_row_starts)
            max_blocks = max(max_blocks, len(sample_anchors))

        max_blocks = max(max_blocks, 1)

        anchor_positions = torch.zeros((batch_size, max_blocks), dtype=torch.long, device=device)
        segment_lens = torch.zeros((batch_size, max_blocks), dtype=torch.long, device=device)
        row_starts = torch.zeros((batch_size, max_blocks), dtype=torch.long, device=device)
        block_keep_mask = torch.zeros((batch_size, max_blocks), dtype=torch.bool, device=device)

        for batch_idx, sample_anchors in enumerate(all_anchors):
            n_blocks = len(sample_anchors)
            if n_blocks == 0:
                continue
            anchor_positions[batch_idx, :n_blocks] = torch.tensor(sample_anchors, dtype=torch.long, device=device)
            segment_lens[batch_idx, :n_blocks] = torch.tensor(
                all_segment_lens[batch_idx], dtype=torch.long, device=device
            )
            row_starts[batch_idx, :n_blocks] = torch.tensor(all_row_starts[batch_idx], dtype=torch.long, device=device)
            block_keep_mask[batch_idx, :n_blocks] = True

        if attention_mask is not None:
            valid_seq_lens = attention_mask.long().sum(dim=1)
        else:
            valid_seq_lens = torch.full((batch_size,), seq_len, dtype=torch.long, device=device)
        opd_metrics = {
            "valid_anchor_count": int(block_keep_mask.sum().item()),
            "skipped_sample_count": skipped_sample_count,
            "empty_reject_sample_count": empty_reject_sample_count,
            "total_reject_count": total_reject_count,
            "sample_count": batch_size,
        }
        return anchor_positions, segment_lens, row_starts, block_keep_mask, valid_seq_lens, opd_metrics

    def _forward_opd(
        self,
        *,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.LongTensor],
        prompt_lengths: torch.LongTensor,
        response_lengths: torch.LongTensor,
        reject_token_indices: torch.LongTensor,
        calculate_entropy: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        if input_ids.dim() != 2:
            raise ValueError(f"DFLASH OPD requires padded 2D input_ids, got shape={tuple(input_ids.shape)}.")

        target_kwargs = dict(kwargs)
        target_kwargs.pop("dflash_prompt_lengths", None)
        target_kwargs.pop("dflash_response_lengths", None)
        target_kwargs.pop("dflash_reject_token_indices", None)
        target_kwargs.pop("dflash_calculate_entropy", None)

        with torch.no_grad():
            teacher_outputs = self.main_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
                **target_kwargs,
            )
            if teacher_outputs.hidden_states is None:
                raise RuntimeError("Teacher model did not return hidden states required by DFLASH draft.")
            target_hidden = self._extract_target_hidden(teacher_outputs.hidden_states)

        # SGLang DFLASH uses block_size as the total block length: one anchor
        # token plus block_size - 1 future-token predictions.
        draft_block_size = self._get_block_size()
        anchor_positions, segment_lens, row_starts, block_keep_mask, valid_seq_lens, opd_metrics = (
            self._build_opd_anchor_plan(
                input_ids=input_ids,
                attention_mask=attention_mask,
                prompt_lengths=prompt_lengths,
                response_lengths=response_lengths,
                reject_token_indices=reject_token_indices,
                draft_block_size=draft_block_size,
            )
        )

        batch_size, seq_len = input_ids.shape
        if not bool(block_keep_mask.any()):
            trainable_param = next((param for param in self.draft_model.parameters() if param.requires_grad), None)
            if trainable_param is None:
                raise RuntimeError("DFLASH OPD requires at least one trainable draft parameter.")
            zero_with_grad = trainable_param.flatten()[0].float() * 0.0
            log_probs_by_seq = torch.zeros(
                (batch_size, seq_len), dtype=torch.float32, device=input_ids.device
            ) + zero_with_grad
            loss_mask_by_seq = torch.zeros((batch_size, seq_len), dtype=torch.float32, device=input_ids.device)
            output = {
                "dflash_log_probs": log_probs_by_seq,
                "dflash_loss_mask": loss_mask_by_seq,
                "dflash_opd_valid_anchor_count": log_probs_by_seq.new_tensor(opd_metrics["valid_anchor_count"]),
                "dflash_opd_skipped_sample_count": log_probs_by_seq.new_tensor(opd_metrics["skipped_sample_count"]),
                "dflash_opd_empty_reject_sample_count": log_probs_by_seq.new_tensor(
                    opd_metrics["empty_reject_sample_count"]
                ),
                "dflash_opd_total_reject_count": log_probs_by_seq.new_tensor(opd_metrics["total_reject_count"]),
                "dflash_opd_sample_count": log_probs_by_seq.new_tensor(opd_metrics["sample_count"]),
                "dflash_opd_target_token_count": loss_mask_by_seq.sum(),
            }
            if calculate_entropy:
                output["dflash_entropy"] = torch.zeros_like(log_probs_by_seq)
            return output

        noise_embedding = self._create_noise_embedding_for_anchors(
            input_ids=input_ids,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            block_size=draft_block_size,
        )
        context_position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        draft_position_ids = self._create_position_ids_for_anchors(anchor_positions, block_size=draft_block_size)
        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)

        attn_impl = getattr(getattr(self.draft_model, "config", None), "_attn_implementation", None)
        if attn_impl == "flex_attention":
            draft_attention_mask = create_dflash_block_mask(
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                seq_len=seq_len,
                block_size=draft_block_size,
                device=input_ids.device,
            )
        else:
            draft_attention_mask = create_dflash_sdpa_mask(
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                seq_len=seq_len,
                block_size=draft_block_size,
                device=input_ids.device,
            )

        with self._draft_sdpa_context():
            draft_outputs = self.draft_model(
                position_ids=full_position_ids,
                attention_mask=draft_attention_mask,
                noise_embedding=noise_embedding,
                target_hidden=target_hidden,
                use_cache=False,
            )
        draft_hidden = draft_outputs[0] if isinstance(draft_outputs, tuple) else draft_outputs
        if hasattr(draft_hidden, "last_hidden_state"):
            draft_hidden = draft_hidden.last_hidden_state

        output_embeddings = self.get_output_embeddings()
        if output_embeddings is None:
            raise RuntimeError("Main model output embeddings are required for composed DFLASH student logits.")

        logits = output_embeddings(draft_hidden)
        log_probs_by_seq = logits.new_zeros((batch_size, seq_len), dtype=torch.float32)
        loss_mask_by_seq = logits.new_zeros((batch_size, seq_len), dtype=torch.float32)
        entropy_by_seq = logits.new_zeros((batch_size, seq_len), dtype=torch.float32) if calculate_entropy else None

        for block_offset in range(1, draft_block_size):
            active_blocks = block_keep_mask & (segment_lens >= block_offset)
            if not bool(active_blocks.any()):
                continue
            block_indices = torch.nonzero(active_blocks, as_tuple=False)
            batch_indices = block_indices[:, 0]
            anchor_block_indices = block_indices[:, 1]
            row_indices = row_starts[batch_indices, anchor_block_indices] + (block_offset - 1)
            label_indices = row_indices + 1
            in_bounds = label_indices < valid_seq_lens[batch_indices]
            if not bool(in_bounds.any()):
                continue
            batch_indices = batch_indices[in_bounds]
            anchor_block_indices = anchor_block_indices[in_bounds]
            row_indices = row_indices[in_bounds]
            label_indices = label_indices[in_bounds]
            flat_draft_indices = anchor_block_indices * draft_block_size + block_offset
            selected_logits = logits[batch_indices, flat_draft_indices, :]
            selected_labels = input_ids[batch_indices, label_indices]
            selected_log_probs_all = F.log_softmax(selected_logits.float(), dim=-1)
            selected_log_probs = selected_log_probs_all.gather(dim=-1, index=selected_labels.unsqueeze(-1)).squeeze(-1)
            log_probs_by_seq[batch_indices, row_indices] = selected_log_probs
            loss_mask_by_seq[batch_indices, row_indices] = 1.0
            if entropy_by_seq is not None:
                selected_entropy = -(selected_log_probs_all.exp() * selected_log_probs_all).sum(dim=-1)
                entropy_by_seq[batch_indices, row_indices] = selected_entropy

        # Return a plain container so FSDP can discover tensors and attach
        # pre-backward hooks. A custom object can leave FSDP in IDLE at backward.
        output = {
            "dflash_log_probs": log_probs_by_seq,
            "dflash_loss_mask": loss_mask_by_seq,
            "dflash_opd_valid_anchor_count": logits.new_tensor(opd_metrics["valid_anchor_count"]),
            "dflash_opd_skipped_sample_count": logits.new_tensor(opd_metrics["skipped_sample_count"]),
            "dflash_opd_empty_reject_sample_count": logits.new_tensor(opd_metrics["empty_reject_sample_count"]),
            "dflash_opd_total_reject_count": logits.new_tensor(opd_metrics["total_reject_count"]),
            "dflash_opd_sample_count": logits.new_tensor(opd_metrics["sample_count"]),
            "dflash_opd_target_token_count": loss_mask_by_seq.sum(),
        }
        if entropy_by_seq is not None:
            output["dflash_entropy"] = entropy_by_seq
        return output

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Any] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = False,
        output_hidden_states: Optional[bool] = False,
        return_dict: Optional[bool] = True,
        dflash_prompt_lengths: Optional[torch.LongTensor] = None,
        dflash_response_lengths: Optional[torch.LongTensor] = None,
        dflash_reject_token_indices: Optional[torch.LongTensor] = None,
        dflash_calculate_entropy: bool = False,
        **kwargs,
    ):
        if input_ids is None and inputs_embeds is None:
            raise ValueError("ComposedDFlashStudentForCausalLM requires either input_ids or inputs_embeds.")

        if dflash_reject_token_indices is not None:
            if dflash_prompt_lengths is None or dflash_response_lengths is None:
                raise ValueError("DFLASH OPD requires prompt and response lengths with reject-token indices.")
            if input_ids is None:
                raise ValueError("DFLASH OPD path requires input_ids.")
            return self._forward_opd(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                prompt_lengths=dflash_prompt_lengths,
                response_lengths=dflash_response_lengths,
                reject_token_indices=dflash_reject_token_indices,
                calculate_entropy=bool(dflash_calculate_entropy),
                **kwargs,
            )

        # Forward the teacher under no_grad to produce DFLASH context features.
        with torch.no_grad():
            teacher_outputs = self.main_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
                **kwargs,
            )
            if teacher_outputs.hidden_states is None:
                raise RuntimeError("Teacher model did not return hidden states required by DFLASH draft.")

            if inputs_embeds is None:
                noise_embedding = self.get_input_embeddings()(input_ids)
            else:
                noise_embedding = inputs_embeds
            target_hidden = self._extract_target_hidden(teacher_outputs.hidden_states)

        draft_position_ids = self._resolve_position_ids(noise_embedding=noise_embedding, position_ids=position_ids)
        draft_outputs = self.draft_model(
            position_ids=draft_position_ids,
            attention_mask=None,
            noise_embedding=noise_embedding,
            target_hidden=target_hidden,
            use_cache=bool(use_cache),
        )

        if isinstance(draft_outputs, tuple):
            draft_hidden = draft_outputs[0]
        elif hasattr(draft_outputs, "last_hidden_state"):
            draft_hidden = draft_outputs.last_hidden_state
        else:
            draft_hidden = draft_outputs

        output_embeddings = self.get_output_embeddings()
        if output_embeddings is None:
            raise RuntimeError("Main model output embeddings are required for composed DFLASH student logits.")
        logits = output_embeddings(draft_hidden)
        model_hidden_states = (draft_hidden,) if output_hidden_states else None

        if not return_dict:
            output = (logits,)
            if model_hidden_states is not None:
                output = output + (model_hidden_states,)
            return output

        return CausalLMOutputWithPast(
            logits=logits,
            hidden_states=model_hidden_states,
        )


def build_composed_dflash_student(
    *,
    main_model_path: str,
    draft_model_path: str,
    torch_dtype: torch.dtype,
    trust_remote_code: bool,
    config: PretrainedConfig,
) -> ComposedDFlashStudentForCausalLM:
    main_model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=main_model_path,
        torch_dtype=torch_dtype,
        config=config,
        trust_remote_code=trust_remote_code,
    )

    try:
        draft_model = AutoModel.from_pretrained(
            pretrained_model_name_or_path=draft_model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )
    except OSError as exc:
        logger.warning(
            "Failed to load draft model weights from %s (%s). Falling back to config-only initialization.",
            draft_model_path,
            exc,
        )
        draft_config = AutoConfig.from_pretrained(draft_model_path, trust_remote_code=True)
        draft_model = AutoModel.from_config(draft_config, trust_remote_code=True)

    model = ComposedDFlashStudentForCausalLM(config=config, main_model=main_model, draft_model=draft_model)
    return model
