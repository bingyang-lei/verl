## 这个项目的整体目标是：
**online的训练投机解码中的draft model，teacher模型是主模型，student是使用draft model进行投机解码的主模型，训练时不加也不用计算ref loss，也不需要reward。teacher model路径：/mnt/shared-storage-user/p1-shared/Qwen/Qwen3-4B，draft model路径：/mnt/shared-storage-user/leihaodi/imo/SpecForge/outputs/qwen3-4b-dflash_data/epoch_5_step_295000，rollout使用sglang后端，rollout时使用draft model去加速**，启动sglang server的命令如下：
```
python -m sglang.launch_server \
    --model-path /mnt/shared-storage-user/p1-shared/Qwen/Qwen3-4B \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path /mnt/shared-storage-user/leihaodi/imo/SpecForge/outputs/qwen3-4b-dflash_data/epoch_5_step_295000 \
    --tp-size 1 \
    --dtype bfloat16 \
    --attention-backend fa3 \
    --mem-fraction-static 0.3 \
    --trust-remote-code
```

## 目前对dflash draft modelOPD的实现存在较大问题
最大的问题是, 目前的范式是：

sglang后端在开启投机采样的情况下进行rollout->生成 response / sampled tokens->得到一批 sample->同一批 sample 送到 teacher 模型->teacher 计算 teacher logprobs->同一批 sample 送到 actor(student)->student做一次前向，得到 student logprobs，然后计算distillation loss，进行参数更新。
这个范式忽略了一点：draft model没有做一次前向prefill就得到全部序列的log_prob的能力，必须逐块的生成

因此，下面应该改成这样的范式：

sglang在投机采样的情况下进行rollout生成，同时记下每个sample中，每一次draft model起草草稿，在验证时被target model拒绝的的地方的idx_list（一般如果接受率是6，大概一个长度4096的回复，会有500-600个这种被拒绝的地方，如果起草一个16大小的block全部被接受，那么这次的idx就是最后那个被接受的位置+1） -> 生成reponse, 得到一批 sample->这批sample先送到teacher model进行prefill，得到teacher_log_probs和teacher对这个样本的hidden_states。-> **用每个样本，返回的被拒绝的地方，作为类似/mnt/shared-storage-user/leihaodi/imo/SpecForge/scripts/train_dflash.py中，训练dflash模型的anchor，再借助刚刚teacher对这个样本的hidden_states，在每一个anchor位置上，进行draft model的起草，得到student_log_probs, 但注意，要对目前产生的student_log_probs进行截断，截断到下一个anchor位置（左开右闭，下面会有例子解释具体截断规则）。这样，把每一个anchor位置处开始生成的student_log_probs拼起来，就得到了一整个样本的student_log_probs** -> 然后计算distillation loss，进行参数更新。
用一个简单例子解释截断student_log_probs的规则：
假设一个样本，为prompt+{a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q}(每个字母代表一个token)，其中，sglang返回的被target model拒绝的的地方的idx_list为：5, 11, 16(从0开始计数，这说明其中f, l, q这三个token，是在sglang的投机解码中，由target model生成的)，则anchor为：-1,5,11,16，因此起草时，会分别用prompt, prompt+{a,b,c,d,e,f}, prompt+{a,b,c,d,e,f,g,h,i,j,k,l}, prompt+{a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q}作为已知context，然后结合之前计算teacher_log_probs时，已经得到prompt+{a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q}这条样本全文的hidden_states，因此可以按需取用。下面以第二个anchor为例展示截断：已知的context为prompt+{a,b,c,d,e,f}，因为block_size为16，起草时会生成后面16个token的logits，截断到下一个token即l的位置，也就是draft model会生成它认为的后16个token,但只保留g’,h‘,i’,j‘,k’,l‘这六个，得到这六个的students_log_probs用于计算loss。

同时，还有一些小问题，比如目前在/mnt/shared-storage-user/leihaodi/opd/verl/verl/models/transformers/dflash_student.py文件中，对于class ComposedDFlashStudentForCausalLM类的实现，在构造noise_embedding的方式，构造atten_mask的方式等方面，也存在问题。这些都可以参考/mnt/shared-storage-user/leihaodi/imo/SpecForge/scripts/train_dflash.py中，给定anchor列表，让draft model生成对于后续token预测时，构造noise_embedding，atten_mask的做法。

## 总结
请你根据我的要求，对目前的opd框架进行修改，你可以修改/mnt/shared-storage-user/leihaodi/opd文件下面的任何东西，我使用的sglang后端就位于/mnt/shared-storage-user/leihaodi/opd/sglang-dflash。在借助anchor生成student_log_probs时，可以借鉴/mnt/shared-storage-user/leihaodi/imo/SpecForge/scripts/train_dflash.py中的做法，但注意它里面是不包括截断的，因此截断逻辑按我刚刚给你说的来进行。以及，我们计算loss的方式和/mnt/shared-storage-user/leihaodi/imo/SpecForge/scripts/train_dflash.py中也有所不同，不要学习它里面计算loss的方式，OPD的loss是distillation loss(teacher logprobs vs student logprobs)。