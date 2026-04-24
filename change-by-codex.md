# change-by-codex

本文档记录 Codex 接手本项目后实际做过的修改。范围以 `opd/verl` 仓库中的提交 `1b1e24d3 codex first change` 为起点，包含该提交及之后的提交；另外单独记录了为 OPD metadata 打通而在 `opd/sglang-dflash` 中做过的未提交修改。

本文档不基于 `changes.md` 改写，只按当前 git 历史和实际代码改动整理。

## 提交范围

`opd/verl` 中纳入本文档的提交：

- `1b1e24d3 codex first change`
- `2bdb9f6c change transformer_impl`
- `e7a0358a Fix DFLASH OPD attention mask padding`
- `1e38a379 Disable cuDNN SDPA for DFLASH draft forward`
- `3d535611 Return entropy for DFLASH OPD logprob path`
- `4a3b99fd Skip PPO old logprobs for direct distillation`
- `9b6bbdcf Fix direct distillation old-logprob skip branch`
- `df4c98d7 Bypass PPO advantage for direct distillation`
- `5091844c change on_policy_distillation_trainer/run_qwen_gsm8k.sh`
- `e8269181 Return DFLASH OPD tensors in FSDP-visible dict`
- `ec4ae5db Update DFLASH OPD wandb config`
- `740e4c40 Skip critic metrics when critic is disabled`
- `777722b5 Fallback for empty DFLASH OPD metadata`
- `30d984dd Log DFLASH OPD outliers and rollout metrics`

累计涉及的 `opd/verl` 文件：

- `problems_about_changes.md`
- `examples/on_policy_distillation_trainer/run_qwen_gsm8k.sh`
- `verl/experimental/agent_loop/agent_loop.py`
- `verl/experimental/agent_loop/single_turn_agent_loop.py`
- `verl/models/transformers/dflash_student.py`
- `verl/trainer/distillation/losses.py`
- `verl/trainer/ppo/metric_utils.py`
- `verl/trainer/ppo/ray_trainer.py`
- `verl/workers/engine/fsdp/transformer_impl.py`
- `verl/workers/rollout/sglang_rollout/async_sglang_server.py`

## OPD 训练路径

在 `verl/models/transformers/dflash_student.py` 中为 `ComposedDFlashStudentForCausalLM` 增加了 DFLASH OPD 专用 forward 路径。

主要逻辑如下：

- 训练时先用冻结的 `main_model` 对完整 `prompt + response` 做一次 forward，取得 teacher hidden states，供 draft model 使用。
- 读取 `dflash_prompt_lengths`、`dflash_response_lengths` 和 `dflash_reject_token_indices`，按 SGLang rollout 记录的 DFLASH target/reject 边界构造 anchor plan。
- 对每个样本构造多段 OPD block：第一个 anchor 是 prompt 末尾，后续 anchor 是 reject/target boundary。
- 每段最多保留到下一个 boundary，且受 `draft_block_size` 限制。
- 构造 draft model 所需的 `noise_embedding`，第一个位置放 anchor token，其余位置放 mask token。
- 为 draft forward 构造 attention mask，支持普通 SDPA mask 和 `flex_attention` block mask 两种路径。
- 使用 main model 的 output embedding 把 draft hidden states 投影成 logits。
- 从 logits 中抽取与原始 response token 对齐的 student logprobs，写入 sequence-aligned `dflash_log_probs`。
- 在需要 entropy 时同时返回 sequence-aligned `dflash_entropy`。

后续修正：

- 关闭 draft forward 中的 cuDNN SDPA，以绕过运行中出现的 `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`。
- 将 OPD forward 返回值改成 plain dict，而不是自定义对象，避免 FSDP backward hook 找不到 tensor 导致 `TrainingState.IDLE`。
- 当 response 非空但 `dflash_reject_token_indices=[]` 时，不再直接报错，而是 fallback 到 response 最后一个 token 作为唯一 boundary。这主要覆盖“prefill 产生首 token 后样本立即结束，没有进入 DFLASH verify step”的情况。

## FSDP 输入输出适配

在 `verl/workers/engine/fsdp/transformer_impl.py` 中增加了 composed DFLASH model 的专用输入输出处理。

输入侧：

- 识别当前 FSDP wrapped module 是否为 `ComposedDFlashStudentForCausalLM`。
- 对 DFLASH OPD 路径绕过通用 LM 输入构造，改走 `_prepare_composed_dflash_inputs`。
- 支持 nested tensor 输入，把 `input_ids` 和 `position_ids` pad 成 dense tensor。
- 避免调用当前 PyTorch/CUDA 构建不支持的 `torch.nested.to_padded_tensor` CUDA kernel，改用 `unbind + copy` 手动 padding。
- 对 nested `input_ids` 使用 `input_ids.offsets().diff()` 计算真实 sequence length，并据此重建 `attention_mask`，修复之前 dense max length 与 attention mask 原始 padded length 不一致的问题。
- 从 `prompts` 和 `responses` 计算 prompt/response 真实长度。
- 从 non-tensor batch 读取 `dflash_reject_token_indices`，标准化为 batch-aligned list，再 pad 成 long tensor，空列表用 `-1` 填充。
- 把 `calculate_entropy` 透传为 `dflash_calculate_entropy`。

输出侧：

- 对 OPD forward 返回的 `dflash_log_probs` 和可选 `dflash_entropy` 做格式转换。
- 在 remove-padding/nested 场景下，把 sequence-aligned dense 输出重新转成训练框架期望的 no-padding/nested 表示。
- 在非 nested 场景下按 `attention_mask` 的真实长度拼接有效 token 输出。

这些改动分别解决了：

- `aten::to_padded_tensor` CUDA backend 不可用。
- attention mask 长度和 dense input 长度不一致。
- old logprob path 中 entropy 为 `None`。
- FSDP 自定义输出对象导致 backward hook 状态异常。

## SGLang rollout metadata 接入

在 `verl/workers/rollout/sglang_rollout/async_sglang_server.py` 中：

- 从 SGLang `meta_info["dflash_reject_token_mask"]` 提取为 `dflash_reject_token_indices`。
- 只保留 response token 范围内 mask 为 True 的位置。
- 把该字段放入 `TokenOutput.extra_fields`，供 agent loop 和训练 batch 后续使用。
- 后续又加入了 SGLang speculative rollout 统计字段：
  - `sglang_completion_tokens`
  - `sglang_spec_accept_length`
  - `sglang_spec_verify_ct`
  - `sglang_decode_throughput`
- 当 response 非空但 `dflash_reject_token_indices=[]` 时，写 outlier 日志到 `logs/<EXP_NAME>/outlier.log`。
- outlier 日志为 JSONL，每行包含：
  - `timestamp`
  - `global_steps`
  - `request_id`
  - `finish_reason`
  - `completion_tokens`
  - `dflash_reject_token_mask_len`
  - `prompt_token_ids`
  - `response_token_ids`
  - `prompt_text`
  - `response_text`
  - `sample_text`

在 `verl/experimental/agent_loop/agent_loop.py` 中：

- 让 `AgentLoopOutput.as_dict()` 把 `extra_fields["dflash_reject_token_indices"]` 提升到 top-level output，保证最终能进入 `DataProto.non_tensor_batch`。

在 `verl/experimental/agent_loop/single_turn_agent_loop.py` 中：

- 当 rollout backend 是 SGLang 且 batch 中带有 `experiment_name` 时，把 `experiment_name` 传给 server generate，用于 outlier 日志路径。

## Direct distillation 训练流程

针对 `distillation.distillation_loss.use_policy_gradient=False` 且 `use_task_rewards=False` 的纯 distillation 模式，修改了 PPO trainer 的默认流程。

在 `verl/trainer/distillation/losses.py` 中：

- 当 `use_task_rewards=False` 时，`distillation_ppo_loss` 直接返回 distillation loss，不再先计算 PPO policy loss 再把它置零。
- 这样可以避免纯蒸馏场景依赖 PPO 所需的 old logprob、advantages 等字段。

在 `verl/trainer/ppo/ray_trainer.py` 中：

- 增加 `_is_direct_distillation_only()` 判断。
- direct distillation only 时跳过 old logprob recompute。
- direct distillation only 时不再要求 batch 中必须存在 `old_log_probs`。
- direct distillation only 时不计算 rollout correction。
- direct distillation only 时不计算 PPO advantage，而是填充全零的 `token_level_rewards`、`advantages`、`returns`，以满足后续通用 batch 字段要求。
- 保持每个 batch 的流程仍然是：rollout -> distillation update actor -> sync weights back to SGLang。
- 在 rollout 前向 batch 中加入 `experiment_name`，用于 worker 侧 outlier 日志。
- 在 rollout 结束后把 SGLang speculative metrics 合入训练 metrics。

这些改动解决了：

- `calculate_entropy=False` 或 entropy 未返回时 old logprob path 失败。
- `use_policy_gradient=False` 时仍然进入 PPO old logprob/advantage 逻辑。
- direct distillation 场景下不应该记录或依赖 PPO policy-gradient 相关字段。

## 指标和日志

在 `verl/trainer/ppo/metric_utils.py` 中：

- 修改 `compute_data_metrics`，当 `use_critic=False` 时不再计算和记录 `critic/*` 指标。
- 新增 `compute_sglang_rollout_metrics`，从 rollout 输出的 non-tensor fields 汇总：
  - `rollout/sglang_spec_accept_length = sum(completion_tokens for spec samples) / sum(spec_verify_ct)`
  - `rollout/sglang_throughput = sum(completion_tokens) / gen_time`
- 这些指标会进入原有 `logger.log(data=metrics, step=...)`，因此同时出现在 console 和 W&B。

## 训练脚本改动

在 `examples/on_policy_distillation_trainer/run_qwen_gsm8k.sh` 中做过配置调整，主要是为了让当前 DFLASH OPD 训练在 8xH200 环境下实际跑起来。

已提交过的脚本改动包括：

- 默认设置 `USE_POLICY_GRADIENT=False`。
- 默认设置 `DISTILLATION_LOSS_MODE="k3"`。
- 关闭 `actor_rollout_ref.model.enable_gradient_checkpointing`。
- 设置 W&B project 为 `verl-dflash-opd`，并导出 `WANDB_PROJECT`、`WANDB_NAME="$EXP_NAME"`。
- 修改 `EXP_NAME` 的命名方式。
- 提高 teacher inference `gpu_memory_utilization`。
- 将 distillation `topk` 从 64 调为 1。
- 关闭 actor FSDP param/optimizer offload。
- 注释掉 rollout `gpu_memory_utilization=0.9` 的直接覆盖。
- 把 `trainer.project_name` 改为 `$WANDB_PROJECT`。

注意：当前工作区中 `examples/on_policy_distillation_trainer/run_qwen_gsm8k.sh` 仍有未提交改动。本文档只描述截至当前 HEAD 的已提交脚本改动，不把未提交内容算作 Codex 已提交修改。

## `sglang-dflash` 侧修改

除 `opd/verl` 提交外，还在 `/mnt/shared-storage-user/leihaodi/opd/sglang-dflash` 做过未提交修改，用于让 rollout 返回 OPD 所需的 reject-token metadata。

涉及文件：

- `python/sglang/srt/managers/scheduler_output_processor_mixin.py`
- `python/sglang/srt/speculative/dflash_info.py`

具体改动：

- 在 overlap/spec-v2 speculative path 中，DFLASH 每次 verify step commit token 后，向 `req.customized_info["dflash_reject_token_mask"]` 追加与 committed token 等长的 mask。
- 该 verify step 的最后一个 committed token 被标为 True，因为它是 target model 产生的 boundary。
- 在 non-overlap/spec-v1 DFLASH verify path 中做同样记录：`appended > 0` 时追加 mask，并把最后一个 appended token 标为 True。
- 这些 mask 最终经 SGLang tokenizer manager 放入 `meta_info`，再由 `verl` 的 SGLang rollout adapter 转成 `dflash_reject_token_indices`。

当前已知边界：

- 如果样本在 prefill 生成第一个 token 后立即结束，没有进入 DFLASH verify step，则 SGLang patch 不会产生 True boundary。
- `verl` 侧已经对这种情况加 fallback，并会把该样本写入 `logs/<EXP_NAME>/outlier.log` 供检查。
- 更彻底的做法是在 SGLang prefill 首 token 生成路径也记录一个 DFLASH boundary，但这一步还没有实现。

## 运行中遇到并修复的问题

接手后按运行报错逐步修复过以下问题：

- `torch.nested.to_padded_tensor` 在当前 CUDA backend 不可用。
- nested padding 后 dense sequence length 与原始 attention mask 长度不一致。
- draft model SDPA 触发 cuDNN Frontend sublibrary loading failure。
- old logprob path 中 entropy 为 `None`。
- `use_policy_gradient=False` 时仍然走 PPO old logprob 和 advantage 逻辑。
- 使用 Tracking 对象误调用 `.info()`。
- draft model 自定义输出对象导致 FSDP backward hook 状态为 IDLE。
- gradient checkpointing 与 composed draft forward/FSDP 状态不兼容。
- 没有 critic 时仍输出 12 个全零 critic metrics。
- 个别样本 `dflash_reject_token_indices=[]` 导致 OPD anchor plan 直接报错。

## 当前状态和注意事项

- `opd/verl` 当前 OPD 路径已经支持 SGLang + DFLASH rollout metadata 驱动的 direct distillation。
- 当前 direct distillation 设置下，训练仍然是每个 dataloader batch 做一次 rollout、一次 actor update、一次权重同步到 SGLang。
- `sglang-dflash` 的 reject-token metadata patch 仍是未提交状态，需要在对应仓库中单独提交或确认保留。
- `opd/verl/examples/on_policy_distillation_trainer/run_qwen_gsm8k.sh` 当前仍有未提交配置改动，本文件没有把那部分未提交差异计入已提交修改。
