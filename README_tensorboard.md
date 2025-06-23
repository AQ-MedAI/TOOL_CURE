# TensorBoard 训练可视化指南

## 概述

VERL框架支持TensorBoard可视化，可以实时查看训练过程中的各种指标，包括损失函数、奖励值、学习率等。

## 配置说明

### 1. 训练脚本配置

所有训练脚本已更新为支持TensorBoard：

- `train_medical_intent_extreme.sh` - 最保守配置
- `train_medical_intent_conservative.sh` - 保守配置  
- `train_medical_intent.sh` - 标准配置

主要配置项：
```bash
trainer.logger=['console','tensorboard']  # 启用TensorBoard日志
trainer.project_name=medical_intent       # 项目名称
trainer.experiment_name=medical_intent_xxx # 实验名称
export TENSORBOARD_DIR=/Users/zhangjie/codespace/test/logs/tensorboard  # 日志目录
```

### 2. 日志目录结构

TensorBoard日志将保存在：
```
/Users/zhangjie/codespace/test/logs/tensorboard/
├── medical_intent_extreme/
├── medical_intent_conservative/
└── medical_intent_standard/
```

## 使用方法

### 1. 启动训练

选择任意一个训练脚本运行：
```bash
# 最保守配置
bash train_medical_intent_extreme.sh

# 保守配置
bash train_medical_intent_conservative.sh

# 标准配置
bash train_medical_intent.sh
```

### 2. 启动TensorBoard

在另一个终端窗口运行：
```bash
bash start_tensorboard.sh
```

或者手动启动：
```bash
tensorboard --logdir=/Users/zhangjie/codespace/test/logs/tensorboard --port=6006
```

### 3. 访问TensorBoard

打开浏览器访问：http://localhost:6006

## 可查看的指标

TensorBoard会显示以下训练指标：

### Actor相关指标
- `actor/pg_loss` - PPO策略梯度损失
- `actor/pg_clipfrac` - 策略梯度裁剪比例
- `actor/ppo_kl` - PPO KL散度
- `actor/grad_norm` - 梯度范数
- `actor/lr` - 学习率

### Critic相关指标
- `critic/vf_loss` - 价值函数损失
- `critic/vf_clipfrac` - 价值函数裁剪比例
- `critic/vpred_mean` - 价值预测均值
- `critic/grad_norm` - 梯度范数
- `critic/lr` - 学习率

### 奖励相关指标
- `critic/rewards/mean` - 奖励均值
- `critic/rewards/max` - 奖励最大值
- `critic/rewards/min` - 奖励最小值
- `critic/advantages/mean` - 优势函数均值
- `critic/returns/mean` - 回报均值

### 数据相关指标
- `response_length/mean` - 响应长度均值
- `prompt_length/mean` - 提示长度均值
- `timing/gen` - 生成时间
- `timing/ref` - 参考模型计算时间
- `timing/values` - 价值计算时间

### GRPO特有指标：
- `actor/kl_loss_coef` - KL损失系数
- `actor/kl_loss_type` - KL损失类型（如low_var_kl）
- `algorithm/kl_coef` - KL系数
- `algorithm/kl_penalty` - KL惩罚值

#### 其他：
- `training/rollout_probs_diff_max` - rollout概率差异最大值
- `training/rollout_probs_diff_mean` - rollout概率差异均值
- `training/rollout_probs_diff_std` - rollout概率差异标准差

## 如何解读这些指标

### 训练健康度检查：
1. **损失下降**：`actor/pg_loss` 和 `critic/vf_loss` 应该总体下降
2. **梯度稳定**：`actor/grad_norm` 和 `critic/grad_norm` 不应过大或过小
3. **奖励提升**：`critic/rewards/mean` 应该逐渐提升
4. **优势合理**：`critic/advantages/mean` 应该在合理范围内

### 性能监控：
1. **时间效率**：各阶段耗时应该稳定
2. **内存使用**：通过序列长度指标监控内存使用
3. **收敛性**：通过KL散度和裁剪比例监控训练稳定性


## 安装依赖

如果TensorBoard未安装，运行：
```bash
pip install tensorboard
```

## 注意事项

1. **日志目录**：确保`TENSORBOARD_DIR`环境变量指向正确的目录
2. **端口冲突**：如果6006端口被占用，可以修改`start_tensorboard.sh`中的端口号
3. **实时更新**：TensorBoard会实时更新训练指标，无需重启
4. **多实验对比**：可以在TensorBoard中同时查看多个实验的结果进行对比

## 故障排除

### 1. TensorBoard无法启动
```bash
# 检查端口是否被占用
lsof -i :6006

# 使用其他端口
tensorboard --logdir=/Users/zhangjie/codespace/test/logs/tensorboard --port=6007
```

### 2. 看不到日志数据
```bash
# 检查日志目录是否存在
ls -la /Users/zhangjie/codespace/test/logs/tensorboard/

# 检查训练是否正在运行
ps aux | grep main_ppo
```

### 3. 权限问题
```bash
# 确保日志目录有写权限
chmod 755 /Users/zhangjie/codespace/test/logs/tensorboard/
``` 