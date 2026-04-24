# DFLASH + OPD Integration Changes

This document summarizes all code and script changes made during the DFLASH speculative-decoding integration into the `verl` OPD training path, and explains the intent behind each change.

## 1. Added a composed DFLASH student model

**File**
- `verl/models/transformers/dflash_student.py`

**Intent**
- Train only the DFLASH draft module while keeping the main Qwen model frozen.
- Reuse the main model for:
  - token embeddings,
  - hidden-state extraction,
  - final LM head projection.
- Match the DFLASH training contract used by SpecForge.

**What changed**
- Added `ComposedDFlashStudentForCausalLM`.
- The composed model:
  - loads a frozen `main_model`,
  - loads a trainable `draft_model`,
  - extracts selected hidden states from the main model,
  - feeds `noise_embedding` and `target_hidden` into the DFLASH draft,
  - projects draft hidden states to logits with the main model output head.
- Added helper path resolution and draft target-layer inference logic.
- Added `build_composed_dflash_student(...)`.

**Why**
- The DFLASH checkpoint is not a standalone causal LM; it is a draft-only module that depends on the target/main model’s hidden states and LM head.

## 2. Made the composed wrapper compatible with Transformers attention checks

**File**
- `verl/models/transformers/dflash_student.py`

**Intent**
- Avoid HuggingFace initialization failures caused by the wrapper model inheriting a config with `flash_attention_2`.

**What changed**
- Normalized the wrapper-level attention implementation to `eager` before calling `PreTrainedModel.__init__`.

**Why**
- The composed wrapper itself does not implement native attention blocks, but Transformers still validates the configured attention backend at wrapper init time.
- Without this adjustment, model creation failed with:
  - `ComposedDFlashStudentForCausalLM does not support Flash Attention 2.0`

## 3. Added gradient checkpointing support to the composed student

**File**
- `verl/models/transformers/dflash_student.py`

**Intent**
- Allow the composed wrapper to participate in the same memory-saving path used by standard HuggingFace models in `verl`.

**What changed**
- Declared `supports_gradient_checkpointing = True`.
- Added:
  - `gradient_checkpointing_enable(...)`
  - `gradient_checkpointing_disable()`
  - `_set_gradient_checkpointing(...)`
- Propagated checkpointing toggles to wrapped submodules (`main_model` and `draft_model`).

**Why**
- The actor engine enables gradient checkpointing during model build.
- Without these hooks, initialization failed with:
  - `ComposedDFlashStudentForCausalLM does not support gradient checkpointing`

## 4. Integrated the composed student into FSDP model loading

**File**
- `verl/workers/engine/fsdp/transformer_impl.py`

**Intent**
- Let the standard FSDP actor path instantiate the composed DFLASH student when requested by config.

**What changed**
- Added detection for:
  - `verl_composed_dflash_student`
  - `verl_dflash_main_model_path`
  - `verl_dflash_draft_model_path`
- When enabled, `_build_module()` uses `build_composed_dflash_student(...)` instead of the default `AutoModelForCausalLM.from_pretrained(...)`.

**Why**
- The default HF model-loading path could not represent the composed “frozen target + trainable draft” structure.

## 5. Restricted optimizer construction to trainable parameters only

**File**
- `verl/workers/engine/fsdp/transformer_impl.py`

**Intent**
- Ensure the optimizer updates only the DFLASH draft parameters.

**What changed**
- `_build_optimizer()` now filters `module.parameters()` by `requires_grad=True`.
- Added safety checks for the case where no trainable parameters remain.
- Added logging to show trainable parameter counts.

**Why**
- The main model is intentionally frozen, so optimizing all parameters would be both incorrect and wasteful.

## 6. Tracked trainable parameter names for rollout sync

**File**
- `verl/workers/engine/fsdp/transformer_impl.py`

**Intent**
- Support draft-only tensor export for rollout weight updates.

**What changed**
- Stored `_trainable_param_names` after model initialization.
- Extended `get_per_tensor_param(...)` with `trainable_only=True`.
- Added wrapper-name normalization for `_fsdp_wrapped_module.` and `module.` prefixes when filtering state dict entries.

**Why**
- The rollout server only needs updated draft weights, not the frozen main model tensors.

## 7. Enabled FSDP1 compatibility with mixed frozen/trainable parameters

**File**
- `verl/workers/engine/fsdp/transformer_impl.py`

**Intent**
- Avoid FSDP flattening failures for a model that mixes frozen and trainable parameters.

**What changed**
- When the composed DFLASH student is enabled under FSDP1, the actor path now forces:
  - `use_orig_params=True`

**Why**
- PyTorch FSDP1 with `use_orig_params=False` requires uniform `requires_grad` inside flattened parameter handles.
- The composed student violates that assumption by design.
- Without this change, initialization failed with:
  - `Must flatten tensors with uniform requires_grad when use_orig_params=False`

## 8. Updated actor-to-rollout weight sync for draft-only updates

**Files**
- `verl/workers/engine_workers.py`
- `verl/workers/rollout/sglang_rollout/sglang_rollout.py`
- `verl/workers/rollout/sglang_rollout/http_server_engine.py`

**Intent**
- Push only the updated DFLASH draft tensors into the speculative SGLang server.

**What changed**
- `engine_workers.py`
  - detects composed DFLASH student mode,
  - requests `trainable_only=True` tensors from the actor engine,
  - passes `dflash_draft_only=True` into rollout sync.
- `sglang_rollout.py`
  - added draft-only tensor filtering,
  - remaps names from composed namespace to SGLang DFLASH draft namespace,
  - added an update path that can target the draft worker explicitly,
  - raises a clear error if no draft tensors are found.
- `http_server_engine.py`
  - forwards `disable_draft_model` metadata in tensor-update HTTP requests when present.

**Why**
- The speculative SGLang runtime uses a separate draft model namespace and worker path.
- The previous rollout sync only supported generic base-model or LoRA-style updates.

## 9. Made SGLang launch compatible with newer/forked subprocess APIs

**File**
- `verl/workers/rollout/sglang_rollout/async_sglang_server.py`

**Intent**
- Support both legacy and new SGLang launch APIs without depending on fragile version checks.

**What changed**
- Replaced pure version-based branching with symbol-based detection:
  - prefer `Engine._launch_subprocesses` when available,
  - otherwise fall back to module-level `_launch_subprocesses`.

**Why**
- In the `sglang-dflash` tree, `_launch_subprocesses` was moved into `Engine`, but version strings were not reliable enough for the old detection logic.
- Without this change, rollout server startup failed with:
  - `ImportError: cannot import name '_launch_subprocesses'`

## 10. Updated the OPD example launch script for DFLASH speculative rollout

**File**
- `examples/on_policy_distillation_trainer/run_qwen_gsm8k.sh`

**Intent**
- Turn the example into a runnable DFLASH + OPD training script for the composed student path.

**What changed**
- Switched rollout backend to:
  - `sglang`
- Pointed the actor/main path to:
  - `/mnt/shared-storage-user/p1-shared/Qwen/Qwen3-4B`
- Pointed the DFLASH draft path to:
  - `/mnt/shared-storage-user/leihaodi/imo/SpecForge/outputs/qwen3-4b-dflash_data/epoch_5_step_295000`
- Enabled composed-student override flags:
  - `verl_composed_dflash_student=True`
  - `verl_dflash_main_model_path=...`
  - `verl_dflash_draft_model_path=...`
- Explicitly disabled KL/ref logic:
  - `actor_rollout_ref.actor.use_kl_loss=False`
  - `algorithm.use_kl_in_reward=False`
- Added speculative SGLang settings under `engine_kwargs.sglang`, including:
  - `speculative_algorithm=DFLASH`
  - `speculative_draft_model_path=...`
  - `tp_size=1`
  - `dtype=bfloat16`
  - `attention_backend=fa3`
  - `mem_fraction_static=0.3`
  - `trust_remote_code=True`

**Why**
- The original example targeted a standard student model and did not enable the DFLASH speculative path.

## 11. Switched W&B logging to offline mode

**File**
- `examples/on_policy_distillation_trainer/run_qwen_gsm8k.sh`

**Intent**
- Avoid syncing to the W&B cloud during local experimentation.

**What changed**
- Added:
  - `export WANDB_MODE=offline`
  - `export WANDB_DIR=...`

**Why**
- Requested behavior for local/offline experiments.

## 12. Switched the script to use preprocessed local JSONL datasets directly

**File**
- `examples/on_policy_distillation_trainer/run_qwen_gsm8k.sh`

**Intent**
- Use the already prepared prompt-only datasets instead of preprocessing raw JSONL inside the launch script.

**What changed**
- Replaced the raw/preprocessed inline conversion logic with direct paths:
  - `TRAIN_JSONL=/mnt/shared-storage-user/leihaodi/opd/data/merged_math4w_code4w_user_prompt.jsonl`
  - `TEST_JSONL=/mnt/shared-storage-user/leihaodi/opd/data/merged_test_benchmarks_user_prompt.jsonl`
- Set:
  - `TRAIN_FILES="['$TRAIN_JSONL']"`
  - `TEST_FILES="['$TEST_JSONL']"`

**Why**
- The data had already been prepared externally in the required `prompt` format.

## 13. Fixed Ray local startup behavior in the launch script

**File**
- `examples/on_policy_distillation_trainer/run_qwen_gsm8k.sh`

**Intent**
- Force local Ray usage and avoid accidental connections to stale remote cluster addresses during development runs.

**What changed**
- Added:
  - `unset RAY_ADDRESS`
  - `pkill -9 ray`
  - `export RAY_ADDRESS=local`

**Why**
- The training script was attempting to reconnect to an old Ray head at a stale IP/port.

## 14. Disabled agent reward loop for pure distillation-without-task-reward

**File**
- `verl/trainer/ppo/ray_trainer.py`

**Intent**
- Prevent the rollout path from trying to compute rule-based rewards when task rewards are explicitly disabled.

**What changed**
- Updated the `enable_agent_reward_loop` condition so that reward streaming is disabled when:
  - distillation is enabled, and
  - `distillation.distillation_loss.use_task_rewards=False`

**Why**
- The new datasets only contain prompts and do not include `reward_model.ground_truth`.
- Without this change, reward-loop workers still tried to score samples and failed with:
  - `KeyError: 'reward_model'`

## 15. Disabled validation in the pure-OPD script

**File**
- `examples/on_policy_distillation_trainer/run_qwen_gsm8k.sh`

**Intent**
- Avoid validation-time failures when the validation dataset has no ground-truth reward fields.

**What changed**
- Changed:
  - `trainer.test_freq=5`
  - to
  - `trainer.test_freq=-1`

**Why**
- Validation in the current PPO trainer still assumes reward-based evaluation and expects reward-related fields or scores.
- The prompt-only validation dataset does not provide those fields.

## 16. Added zero-reward fallback when `rm_scores` are absent

**File**
- `verl/trainer/ppo/reward.py`

**Intent**
- Keep the training loop alive when task rewards are intentionally disabled and no reward model scores are produced.

**What changed**
- `extract_reward(batch)` now:
  - uses `batch.batch["rm_scores"]` if present,
  - otherwise creates an all-zero reward tensor from `response_mask`.

**Why**
- The PPO trainer still extracts rewards unconditionally in the training loop.
- For pure OPD, this reward should act as a no-op instead of crashing with:
  - `KeyError: 'rm_scores'`

## 17. Small compatibility / robustness adjustments made along the way

**Files**
- `verl/models/transformers/dflash_student.py`
- `verl/trainer/ppo/reward.py`

**Intent**
- Remove small runtime and typing hazards encountered while iterating on the integration.

**What changed**
- Added safe output-embedding checks before producing logits.
- Adjusted method signatures to better align with HF base classes.
- Added fallback reward creation using `response_mask`.

**Why**
- These changes were needed to keep the composed model and the no-reward training path stable enough to continue debugging the integration.

## Current training semantics after these changes

With the current script and trainer patches, the intended behavior is:

- train a composed student made of:
  - frozen Qwen3 main model,
  - trainable DFLASH draft module;
- optimize only draft parameters;
- use SGLang speculative decoding with DFLASH draft weights;
- sync only draft weights into the rollout server;
- run in offline W&B mode;
- use prompt-only JSONL train/test datasets;
- disable task rewards and skip reward-loop scoring;
- skip validation for this pure-OPD setup;
- allow missing `rm_scores` by falling back to zero rewards.

## Important note

Several of the later changes were debugging-driven compatibility fixes. The code path is now much closer to a true "pure OPD / no task reward" training setup, but it was adapted incrementally around the existing PPO trainer assumptions rather than rewritten from scratch for a reward-free distillation-only workflow.
