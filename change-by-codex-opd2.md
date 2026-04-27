# Codex OPD2 修改说明

## 背景

这次修改的目标是在现有 OPD 训练里，额外利用 DFLASH verify 阶段被 target model 拒绝的 draft token。原来的 OPD 主要训练最终 response 上的 token；但 DFLASH rollout 过程中，draft model 会提出一段未来 token，target model 在 verify 时会接受前缀并丢弃后缀。被丢弃的 draft suffix 正好暴露了 draft model 的高价值错误，因此现在把这些 token 也加入蒸馏损失。

实现上没有做逐样本 teacher replay，也没有保存完整 vocab logits。SGLang verify 时已经算过 target logits，所以这里只额外保存标量信息：anchor、draft offset、draft token id、target logprob。

## SGLang 侧修改

修改文件：

- `/mnt/shared-storage-user/leihaodi/opd/sglang-dflash/python/sglang/srt/speculative/dflash_info.py`
- `/mnt/shared-storage-user/leihaodi/opd/sglang-dflash/python/sglang/srt/speculative/dflash_worker_v2.py`
- `/mnt/shared-storage-user/leihaodi/opd/sglang-dflash/python/sglang/srt/speculative/dflash_utils.py`
- `/mnt/shared-storage-user/leihaodi/opd/sglang-dflash/python/sglang/srt/managers/customized_info_utils.py`
- `/mnt/shared-storage-user/leihaodi/opd/sglang-dflash/python/sglang/srt/managers/scheduler_output_processor_mixin.py`
- `/mnt/shared-storage-user/leihaodi/opd/sglang-dflash/python/sglang/srt/managers/utils.py`

主要变化：

- 在 DFLASH verify 后，找出 `accept_len` 之后被拒绝的 draft suffix。
- 记录四个 meta 字段：
  - `dflash_rejected_draft_anchor_indices`
  - `dflash_rejected_draft_offsets`
  - `dflash_rejected_draft_token_ids`
  - `dflash_rejected_draft_teacher_logprobs`
- teacher logprob 直接来自本次 verify 的 target logits；如果是采样 verify，则按 temperature/top-k/top-p 后的 target 分布计算。
- 如果请求在到达拒绝点之前就因为 stop/eos 结束，不记录 rejected suffix。
- customized info 内部仍按 token offset 对齐，避免 streaming / detokenizer 切片错位；发到 verl 之前再展平成每个请求的 flat list。

为什么这样改：

- target verify logits 已经在 rollout 中算过，复用它最省。
- 只保存标量 logprob，避免传输完整 logits/top-k 分布。
- token-aligned customized info 能兼容 SGLang 已有的流式输出和 detokenizer 聚合逻辑。

## verl 侧修改

修改文件：

- `/mnt/shared-storage-user/leihaodi/opd/verl/verl/workers/rollout/sglang_rollout/async_sglang_server.py`
- `/mnt/shared-storage-user/leihaodi/opd/verl/verl/experimental/agent_loop/agent_loop.py`
- `/mnt/shared-storage-user/leihaodi/opd/verl/verl/workers/engine/fsdp/transformer_impl.py`
- `/mnt/shared-storage-user/leihaodi/opd/verl/verl/models/transformers/dflash_student.py`
- `/mnt/shared-storage-user/leihaodi/opd/verl/verl/trainer/distillation/losses.py`
- `/mnt/shared-storage-user/leihaodi/opd/verl/verl/workers/config/distillation.py`
- `/mnt/shared-storage-user/leihaodi/opd/verl/verl/trainer/config/distillation/distillation.yaml`

主要变化：

- SGLang rollout adapter 读取新的 `meta_info` 字段，并放入 rollout `extra_fields`。
- agent loop 把这些字段保留到 batch 的 non-tensor 数据里。
- FSDP engine 把 ragged list 规整成 padded tensor：anchor、offset、token id、teacher logprob、mask。
- `ComposedDFlashStudentForCausalLM` 复用已有 draft forward，不额外逐步 replay：
  - 原有 response-token OPD 仍照常计算。
  - 额外把 rejected draft token 对应的 anchor 加入同一个 batched draft forward。
  - 按 `(anchor, draft_offset)` 取 draft logits，并 gather rejected token id 的 student logprob。
  - 返回 flat 的 rejected student logprob、teacher logprob 和 mask。
- distillation loss 对 rejected stream 使用同一个 `kl_penalty()` 路径；当前支持 `k3` 这类 estimator loss。
- response stream 和 rejected draft stream 采用加权 token mean，默认权重都是 `1.0`：
  - `distillation.distillation_loss.response_stream_weight=1.0`
  - `distillation.distillation_loss.rejected_draft_stream_weight=1.0`
- 如果开启 `use_policy_gradient=True` 或使用 `forward_kl_topk` 且存在 rejected draft token，会直接报错。原因是 rejected draft token 没有 rollout old-logprob，也没有 top-k teacher 分布，不能走这两条训练路径。

为什么这样改：

- 保留原有最终 response OPD，避免破坏已有训练信号。
- rejected suffix 是额外高密度监督，数量多时自然会在 token mean 中占更大比重。
- 只复用一次 draft batched forward，避免慢的逐样本序列重放。

## 测试与检查

新增/扩展测试：

- `/mnt/shared-storage-user/leihaodi/opd/sglang-dflash/test/unit/test_dflash_customized_info.py`
- `/mnt/shared-storage-user/leihaodi/opd/verl/tests/workers/test_dflash_opd_on_cpu.py`

已完成检查：

- `python /mnt/shared-storage-user/leihaodi/opd/sglang-dflash/test/unit/test_dflash_customized_info.py` 通过。
- `python -m py_compile` 覆盖所有修改过的 Python 文件，通过。
- `git diff --check` 在 `sglang-dflash` 和 `verl` 两个仓库均通过。

未能在当前 Codex shell 完整运行：

- `pytest ...`：当前环境没有安装 `pytest`。
- `verl/tests/workers/test_dflash_opd_on_cpu.py`：当前 `/usr/bin/python3` 没有 `torch`。

## 现在能否直接运行 run_qwen_gsm8k.sh

脚本路径：

`/mnt/shared-storage-user/leihaodi/opd/verl/examples/on_policy_distillation_trainer/run_qwen_gsm8k.sh`

从配置上看，这个脚本可以触发这次新增的 rejected draft OPD 路径，因为它满足关键条件：

- `ROLLOUT_NAME="sglang"`
- `+actor_rollout_ref.rollout.engine_kwargs.sglang.speculative_algorithm=DFLASH`
- `DISTILLATION_LOSS_MODE="k3"`
- `USE_POLICY_GRADIENT=False`
- `actor_rollout_ref.model.override_config.verl_composed_dflash_student=True`

但直接运行前需要确认三个前提：

1. 当前 shell 已经进入正确训练环境。脚本里的 conda activate 行现在是注释：
   `# source /mnt/shared-storage-user/p1-shared/leihaodi/miniconda3/bin/activate verl`
   如果不先激活环境，当前系统 Python 可能没有 `torch`。

2. 训练运行时导入的是这份修改过的 `sglang-dflash`。如果环境里安装的是旧版 sglang，那么 rollout 不会产生新增的 rejected draft metadata，新增 loss stream 也就不会生效。需要确认 `sglang` 是 editable install 到 `/mnt/shared-storage-user/leihaodi/opd/sglang-dflash/python`，或 `PYTHONPATH` 指向这份源码。

3. 脚本开头会执行：
   `pkill -9 ray`
   `pkill -9 python`
   这会杀掉当前用户相关的 Ray/Python 进程。只有在你确认机器上没有其他重要任务时再直接运行。

另外，当前脚本里 `TEMPERATURE=1.0`，并同时用于 teacher inference 和 rollout。如果你想跑确定性 greedy 版本，需要把这里改成 `0.0` 或恢复脚本中注释掉的 greedy/top-k/top-p 配置。
