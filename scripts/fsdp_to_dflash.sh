step_names=(global_step_200 global_step_400)
# train-merged_math4w_code4w_user_prompt train-8w_plus_test_user_prompt train-8w_plus_test_user_prompt-update-accumulation-steps
train_names=(train-8w_plus_test_user_prompt-update-accumulation-steps)
cd /mnt/shared-storage-user/leihaodi/opd/verl
for train_name in "${train_names[@]}"; do
    for step_name in "${step_names[@]}"; do
        python scripts/extract_dflash_draft_from_fsdp.py \
            --actor-dir /mnt/shared-storage-user/cuiganqu/verl-opd/train-merged_math4w_code4w_user_prompt-aaa/${step_name}/actor \
            --reference-draft-dir /mnt/shared-storage-user/leihaodi/imo/SpecForge/outputs/qwen3-4b-dflash_data/epoch_5_step_295000 \
            --target-dir /mnt/shared-storage-user/cuiganqu/verl-opd/train-merged_math4w_code4w_user_prompt-aaa/${step_name}/draft_model
    done
done

# step_names=(global_step_300 global_step_1200 global_step_1500)
# # train-merged_math4w_code4w_user_prompt train-8w_plus_test_user_prompt train-8w_plus_test_user_prompt-update-accumulation-steps
# train_names=(train-8w_plus_test_user_prompt-update-accumulation-steps)
# cd /mnt/shared-storage-user/leihaodi/opd/verl
# for train_name in "${train_names[@]}"; do
#     for step_name in "${step_names[@]}"; do
#         python scripts/extract_dflash_draft_from_fsdp.py \
#             --actor-dir checkpoints/verl-dflash-opd/fsdp/student-teacher/loss-k3/${train_name}/${step_name}/actor \
#             --reference-draft-dir /mnt/shared-storage-user/leihaodi/imo/SpecForge/outputs/qwen3-4b-dflash_data/epoch_5_step_295000 \
#             --target-dir checkpoints/verl-dflash-opd/fsdp/student-teacher/loss-k3/${train_name}/${step_name}/draft_model
#     done
# done