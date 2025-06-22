#!/bin/bash

# 创建checkpoint保存目录
echo "创建checkpoint保存目录..."

# 基础目录
BASE_DIR="/Users/zhangjie/codespace/test/checkpoints"

# 创建各个配置的checkpoint目录
mkdir -p "$BASE_DIR/medical_intent_extreme_4a100"
mkdir -p "$BASE_DIR/medical_intent_conservative_4a100"
mkdir -p "$BASE_DIR/medical_intent_standard_4a100"
mkdir -p "$BASE_DIR/medical_intent_high_performance_4a100"

echo "已创建以下checkpoint目录："
echo "  - $BASE_DIR/medical_intent_extreme_4a100"
echo "  - $BASE_DIR/medical_intent_conservative_4a100"
echo "  - $BASE_DIR/medical_intent_standard_4a100"
echo "  - $BASE_DIR/medical_intent_high_performance_4a100"

echo "目录创建完成！" 