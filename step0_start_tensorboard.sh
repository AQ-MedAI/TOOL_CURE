# start_tensorboard.sh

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

@workspace/verl/step0_start_tensorboard.sh  
这个是对应训练代码里面的启动tensorboard的脚本吗？ 比如 trainer.logger=['console','tensorboard'] 的话，需要启动tensorboard吗？
以及 logdir 的地址就写为 /Users/wanyi/Desktop/data/WSDM-ToolCure/workspace/verl/rlla_grpo_logs/temp/tensorboard 这个吗？
（export TENSORBOARD_DIR=/ossfs/workspace/verl/rlla_grpo_logs/temp/tensorboard）
