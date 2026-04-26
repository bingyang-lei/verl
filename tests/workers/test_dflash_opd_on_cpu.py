import torch
from tensordict import TensorDict

from verl.models.transformers.dflash_student import ComposedDFlashStudentForCausalLM
from verl.trainer.distillation.losses import get_effective_distillation_response_mask
from verl.utils import tensordict_utils as tu
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.rollout.sglang_rollout.utils import align_dflash_reject_token_mask


def test_align_dflash_reject_token_mask_adds_prefill_token():
    assert align_dflash_reject_token_mask([False, True, False], response_len=4) == [
        False,
        False,
        True,
        False,
    ]
    assert align_dflash_reject_token_mask([False, True, False, True], response_len=4) == [
        False,
        True,
        False,
        True,
    ]
    assert align_dflash_reject_token_mask([True], response_len=4) == [False, True, False, False]


def test_prepare_composed_dflash_inputs_preserves_true_lengths_after_no_padding():
    prompts = torch.tensor([[0, 0, 11, 12, 13], [21, 22, 23, 24, 25]], dtype=torch.long)
    responses = torch.tensor([[31, 32, 0, 0], [41, 42, 43, 0]], dtype=torch.long)
    padded_input_ids = torch.cat([prompts, responses], dim=1)
    attention_mask = torch.tensor(
        [[0, 0, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.long
    )
    padded_position_ids = torch.arange(padded_input_ids.shape[1], dtype=torch.long).unsqueeze(0).expand_as(
        padded_input_ids
    )
    response_mask = attention_mask[:, prompts.shape[1] :]
    input_ids = torch.nested.as_nested_tensor(
        [padded_input_ids[i, attention_mask[i].bool()] for i in range(2)], layout=torch.jagged
    )
    position_ids = torch.nested.as_nested_tensor(
        [padded_position_ids[i, attention_mask[i].bool()] for i in range(2)], layout=torch.jagged
    )

    batch = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "response_mask": response_mask,
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(batch, dflash_reject_token_indices=[[1], [2]])

    engine = object.__new__(FSDPEngineWithLMHead)
    model_inputs, output_args = engine._prepare_composed_dflash_inputs(batch)

    assert output_args == {"dflash_opd": True}
    assert model_inputs["dflash_prompt_lengths"].tolist() == [3, 5]
    assert model_inputs["dflash_response_lengths"].tolist() == [2, 3]
    assert model_inputs["input_ids"].tolist() == [
        [11, 12, 13, 31, 32, 0, 0, 0],
        [21, 22, 23, 24, 25, 41, 42, 43],
    ]
    assert model_inputs["attention_mask"].tolist() == [
        [1, 1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
    ]


def test_dflash_anchor_plan_skips_empty_rejects_and_uses_block_size_as_total_length():
    student = object.__new__(ComposedDFlashStudentForCausalLM)
    input_ids = torch.arange(25, dtype=torch.long).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)

    _, segment_lens, _, block_keep_mask, _, metrics = student._build_opd_anchor_plan(
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_lengths=torch.tensor([5]),
        response_lengths=torch.tensor([20]),
        reject_token_indices=torch.tensor([[2]]),
        draft_block_size=16,
    )
    assert metrics["valid_anchor_count"] == 2
    assert int(segment_lens[block_keep_mask].max().item()) == 15

    _, _, _, empty_keep_mask, _, empty_metrics = student._build_opd_anchor_plan(
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_lengths=torch.tensor([5]),
        response_lengths=torch.tensor([20]),
        reject_token_indices=torch.tensor([[-1]]),
        draft_block_size=16,
    )
    assert not bool(empty_keep_mask.any())
    assert empty_metrics["empty_reject_sample_count"] == 1
    assert empty_metrics["skipped_sample_count"] == 1


def test_effective_distillation_response_mask_applies_opd_loss_mask():
    data = TensorDict(
        {
            "prompts": torch.tensor([[1, 2, 3]], dtype=torch.long),
            "responses": torch.tensor([[4, 5, 6, 0]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0]], dtype=torch.long),
            "response_mask": torch.tensor([[1, 1, 1, 0]], dtype=torch.long),
        },
        batch_size=[1],
    )
    model_output = {
        "opd_loss_mask": torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
    }

    effective_mask = get_effective_distillation_response_mask(data=data, model_output=model_output)
    assert effective_mask.tolist() == [[True, True, False, False]]
