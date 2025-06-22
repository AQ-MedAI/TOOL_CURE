#!/bin/bash

# 启动TensorBoard查看训练日志
echo "启动TensorBoard..."
echo "日志目录: /Users/zhangjie/codespace/test/logs/tensorboard"
echo "访问地址: http://localhost:6006"

# 检查tensorboard是否已安装
if ! command -v tensorboard &> /dev/null; then
    echo "TensorBoard未安装，正在安装..."
    pip install tensorboard
fi

# 启动TensorBoard
tensorboard --logdir=/Users/zhangjie/codespace/test/logs/tensorboard --port=6006 --host=0.0.0.0 