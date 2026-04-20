
echo " 开始训练奖励模型"

TOKENIZERS_PARALLELISM=false \

accelerate launch --config_file configs/zero2_2gpu.yaml prm/train_prm.py \
    --model_path Qwen/Qwen2.5-Math-1.5B-Instruct \
    --train_path prm_data/prm_train.jsonl \
    --val_path   prm_data/prm_val.jsonl \
    --output_dir prm_data/prm_model \
    --num_epochs 3 \
    --per_device_batch_size 8 \
    --grad_accum 2 \
    --lr 2e-4

echo "--------------------------------------------------------"
echo "🎉 奖励函数训练脚本执行结束！"