# 医疗意图分类训练指南

## 概述
本指南用于训练医疗意图分类模型，使用VERL框架进行PPO强化学习训练。

## 数据格式
- **训练数据**: `/ossfs/workspace/verl/data/intention/train.parquet`
- **验证数据**: `/ossfs/workspace/verl/data/intention/test.parquet`
- **数据源**: `medical_intent_dataset`

## 关键配置调整

### 1. 序列长度调整
由于医疗意图分类的prompt包含59个意图选项的详细描述，需要大幅增加序列长度：

- **max_prompt_length**: 512 → 2048
- **max_response_length**: 256 → 128 (因为只需要输出`<INTENT>`标签)

### 2. Batch Size调整
为了适应长序列，需要减小batch size以避免内存溢出：

- **train_batch_size**: 512 → 256 (标准配置) / 128 (保守配置)
- **ppo_mini_batch_size**: 128 → 64 (标准) / 32 (保守)
- **ppo_micro_batch_size_per_gpu**: 8 → 4 (标准) / 2 (保守)

### 3. Reward Manager
使用自定义的CustomRewardManager：
```bash
reward_model.reward_manager="custom"
```

## 训练脚本

### 1. 标准配置
```bash
bash train_intent.sh
```

### 2. YAML配置版本
```bash
bash train_medical_intent.sh
```

### 3. 保守配置（内存不足时使用）
```bash
bash train_medical_intent_conservative.sh
```

## 模型输出格式
模型被训练为在`<INTENT>`标签内输出答案：
- `<INTENT>预约挂号</INTENT>`
- `<INTENT>1</INTENT>` (数字对应意图编号)

## Reward计算
- **正确预测**: 1.0分
- **错误预测**: 0.0分
- **无有效输出**: 0.0分

## 意图类别
共59个医疗意图类别，包括：
- 医保相关：医保码、医保余额查询、医保报销等
- 就医相关：预约挂号、报告查询、在线问诊等
- 其他医疗：疫苗接种、体检、护理服务等

## 注意事项
1. 确保CustomRewardManager已正确配置
2. 监控GPU内存使用情况，必要时使用保守配置
3. 训练过程中会输出prompt、response和reward信息用于调试
4. 建议先用小数据集测试配置是否正确

## 故障排除
- **内存不足**: 使用`train_medical_intent_conservative.sh`
- **序列长度错误**: 检查`max_prompt_length`是否足够
- **Reward计算错误**: 检查CustomRewardManager配置 