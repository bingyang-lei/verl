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
from typing import Any, Callable, Optional, cast

import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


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
        **kwargs,
    ):
        if input_ids is None and inputs_embeds is None:
            raise ValueError("ComposedDFlashStudentForCausalLM requires either input_ids or inputs_embeds.")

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
