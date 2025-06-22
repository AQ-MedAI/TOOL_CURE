#!/bin/bash

# 医疗意图分类数据预处理运行脚本

echo "=== 医疗意图分类数据预处理 ==="
echo "开始时间: $(date)"
echo ""

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到python3，请确保Python环境已安装"
    exit 1
fi

# 检查依赖包
echo "检查依赖包..."
python3 -c "import pandas, numpy, sklearn, openpyxl" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "安装依赖包..."
    pip install pandas numpy scikit-learn openpyxl
fi

# 检查输入文件
input_file="medical_dialogue_data.xlsx"
if [ ! -f "$input_file" ]; then
    echo "错误: 未找到输入文件 $input_file"
    echo "请确保Excel文件在当前目录下"
    echo "或者修改脚本中的文件路径"
    exit 1
fi

echo "找到输入文件: $input_file"
echo ""

# 运行预处理脚本
echo "开始数据预处理..."
python3 med_dataprocess_for_intent.py

# 检查输出
if [ $? -eq 0 ]; then
    echo ""
    echo "=== 预处理完成 ==="
    echo "结束时间: $(date)"
    echo ""
    echo "输出文件位置:"
    echo "  - /Users/zhangjie/codespace/test/verl/data/intention/train.parquet"
    echo "  - /Users/zhangjie/codespace/test/verl/data/intention/test.parquet"
    echo "  - /Users/zhangjie/codespace/test/verl/data/intention/train.xlsx"
    echo "  - /Users/zhangjie/codespace/test/verl/data/intention/test.xlsx"
    echo ""
    echo "可以使用以下命令开始训练:"
    echo "  bash train_medical_intent_extreme.sh"
    echo "  bash train_medical_intent_conservative.sh"
    echo "  bash train_intent.sh"
else
    echo "错误: 数据预处理失败"
    exit 1
fi 