• 当前 OPD 训练路径在常用 remove-padding/nested 输入下会算错 prompt/response 边界，SGLang 返回的 DFLASH boundary metadata 也与 response token index 不对齐。这两点都会直接导致 student
  logprobs 与目标 token/anchor 错位。

  Full review comments:

  - [P1] 用原始 mask 计算 DFLASH prompt/response 长度 — /mnt/shared-storage-user/leihaodi/opd/verl/verl/workers/engine/fsdp/transformer_impl.py:1028-1035
    在 input_ids.is_nested 的 OPD 路径里，这里先把去 padding 后的序列重新 pad 成从 0 开始的 dense，并把 attention_mask 重建为全 1；随后再用 prompts.shape[1] 去切这个新 mask。只要实际
    prompt 短于 max_prompt_length，就会把一大段 response 误算进 prompt，导致 anchor 整体后移、response_len 被截短，短样本甚至会变成 response_len=0 而无法训练。应基于原始 left/right
    padded attention_mask/response_mask 或 dense prompts 的有效 token 数来计算真实长度。
  - [P1] 对齐 DFLASH reject mask 与完整 response — /mnt/shared-storage-user/leihaodi/opd/verl/verl/workers/rollout/sglang_rollout/async_sglang_server.py:564-568
    这里直接把 dflash_reject_token_mask 从 0 开始枚举成 response index，但当前 SGLang DFLASH patch 只在 verify step 里追加 mask；prefill 阶段已经先 append 了第一个生成 token，所以
    mask 的第 0 位实际上对应 token_ids[1]，不是 token_ids[0]。这会把所有 reject/boundary index 左移一位；如果样本在 prefill 首 token 后结束，还可能完全没有该字段，使 empty-list
    fallback 不生效。需要让 SGLang 产出与完整 response 等长的 mask，或在 adapter 侧按缺失的 prefill token 做补齐/offset。