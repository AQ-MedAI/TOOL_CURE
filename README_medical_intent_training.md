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
- **max_length**: 5000 → 10000-12000 (总序列长度限制)

### 2. Batch Size调整
为了适应长序列，需要减小batch size以避免内存溢出：

- **train_batch_size**: 512 → 256 (标准配置) / 128 (保守) / 64 (极保守) / 32 (极端)
- **ppo_mini_batch_size**: 128 → 64 (标准) / 32 (保守) / 16 (极保守) / 8 (极端)
- **ppo_micro_batch_size_per_gpu**: 8 → 4 (标准) / 2 (保守) / 1 (极保守/极端)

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

### 4. 极端保守配置（超长序列时使用）
```bash
bash train_medical_intent_extreme.sh
```

## 模型输出格式
模型被训练为在`<INTENT>`标签内输出答案：
- `<INTENT>预约挂号</INTENT>`
- `<INTENT>1</INTENT>` (数字对应意图编号)

## Reward计算
- **正确预测**: 1.0分
- **错误预测**: 0.0分
- **无有效输出**: 0.0分

> 典型场景举例 - 支持多种输出格式[####、编号、直接名称]
> 模型输出：... #### 预约挂号
> 匹配到“预约挂号”，返回该意图
> 模型输出：答案是: 5
> 匹配到编号5，返回意图列表第5项
> 模型输出：我想查询医保余额
> 匹配到“医保余额查询”，返回该意图

## 意图类别
共59个医疗意图类别，包括：
- 医保相关：医保码、医保余额查询、医保报销等
- 就医相关：预约挂号、报告查询、在线问诊等
- 其他医疗：疫苗接种、体检、护理服务等

## 常见问题解决

### 1. 序列长度超限错误
**错误信息**: `NotImplementedError: sequence_length=5838 is larger than max_length=5000`

**解决方案**:
- 增加 `data.max_length=10000` 或 `data.max_length=12000`
- 减小batch size以节省内存
- 使用极端保守配置

### 2. 内存不足
**解决方案**:
- 使用保守配置或极端保守配置
- 减小 `gpu_memory_utilization` 到 0.4-0.5
- 减小所有batch size参数

### 3. 训练速度慢
**原因**: 长序列和保守配置导致训练速度慢
**解决方案**: 在内存允许的情况下，适当增加batch size

## 注意事项
1. 确保CustomRewardManager已正确配置
2. 监控GPU内存使用情况，必要时使用保守配置
3. 训练过程中会输出prompt、response和reward信息用于调试
4. 建议先用小数据集测试配置是否正确
5. 医疗意图分类的prompt特别长（约3000-6000 tokens），需要相应调整配置

## 故障排除
- **内存不足**: 使用`train_medical_intent_conservative.sh`或`train_medical_intent_extreme.sh`
- **序列长度错误**: 检查`max_length`是否足够（建议≥10000）
- **Reward计算错误**: 检查CustomRewardManager配置
- **训练速度慢**: 在内存允许的情况下增加batch size 