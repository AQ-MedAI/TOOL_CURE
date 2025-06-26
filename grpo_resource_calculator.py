#!/usr/bin/env python3
"""
GRPO训练算力资源估算工具
根据关键参数自动计算所需的算力资源
"""

import math
import json
import argparse
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

class ModelType(Enum):
    QWEN3_1_7B = "qwen3-1.7b"
    QWEN2_5_7B = "qwen2.5-7b"
    QWEN2_5_14B = "qwen2.5-14b"
    QWEN2_5_32B = "qwen2.5-32b"
    QWEN2_5_72B = "qwen2.5-72b"

@dataclass
class ModelConfig:
    name: str
    params: int
    hidden_size: int
    num_layers: int
    num_attention_heads: int

@dataclass
class HardwareConfig:
    gpu_memory_gb: float
    num_gpus: int
    theoretical_tflops: float
    gpu_type: str

@dataclass
class TrainingConfig:
    train_batch_size: int
    max_prompt_length: int
    max_response_length: int
    ppo_micro_batch_size_per_gpu: int
    use_fp16: bool = False
    use_gradient_checkpointing: bool = True
    use_param_offload: bool = False
    use_optimizer_offload: bool = False
    use_dynamic_bsz: bool = False

class GRPOResourceCalculator:
    def __init__(self):
        # 预定义模型配置
        self.model_configs = {
            ModelType.QWEN3_1_7B: ModelConfig("Qwen3-1.7B", 1.7e9, 1024, 16, 16),
            ModelType.QWEN2_5_7B: ModelConfig("Qwen2.5-7B", 7e9, 4096, 32, 32),
            ModelType.QWEN2_5_14B: ModelConfig("Qwen2.5-14B", 14e9, 5120, 40, 40),
            ModelType.QWEN2_5_32B: ModelConfig("Qwen2.5-32B", 32e9, 7168, 56, 56),
            ModelType.QWEN2_5_72B: ModelConfig("Qwen2.5-72B", 72e9, 8192, 80, 64),
        }
        
        # 预定义硬件配置
        self.hardware_configs = {
            "A100-80GB": HardwareConfig(80, 1, 312, "A100-80GB"),
            "A100-40GB": HardwareConfig(40, 1, 312, "A100-40GB"),
            "H100-80GB": HardwareConfig(80, 1, 989, "H100-80GB"),
            "H100-120GB": HardwareConfig(120, 1, 989, "H100-120GB"),
        }
    
    def get_model_config(self, model_type: ModelType) -> ModelConfig:
        return self.model_configs[model_type]
    
    def get_hardware_config(self, gpu_type: str, num_gpus: int) -> HardwareConfig:
        base_config = self.hardware_configs[gpu_type]
        return HardwareConfig(
            gpu_memory_gb=base_config.gpu_memory_gb,
            num_gpus=num_gpus,
            theoretical_tflops=base_config.theoretical_tflops,
            gpu_type=f"{gpu_type}x{num_gpus}"
        )
    
    def calculate_memory_requirements(self, model_config: ModelConfig, 
                                    training_config: TrainingConfig,
                                    hardware_config: HardwareConfig) -> Dict:
        # 1. 模型参数内存
        param_memory_fp32 = model_config.params * 4 / (1024**3)  # GB
        param_memory_fp16 = model_config.params * 2 / (1024**3)   # GB
        
        # 2. 激活内存估算
        max_seq_len = training_config.max_prompt_length + training_config.max_response_length
        micro_batch_size = training_config.ppo_micro_batch_size_per_gpu
        
        # 每token的激活内存
        activation_per_token = model_config.hidden_size * model_config.num_layers * 4 / (1024**3)
        
        # 训练激活内存
        train_activation = max_seq_len * micro_batch_size * activation_per_token
        
        # 使用梯度检查点后的激活内存（减少约75%）
        if training_config.use_gradient_checkpointing:
            train_activation *= 0.25
        
        # 3. 优化器内存
        optimizer_memory_fp32 = param_memory_fp32 * 2  # Adam优化器
        optimizer_memory_fp16 = param_memory_fp16 * 2
        
        # 4. 梯度内存
        gradient_memory_fp32 = param_memory_fp32
        gradient_memory_fp16 = param_memory_fp16
        
        # 5. 其他开销
        other_memory = 5  # GB
        
        # 6. 计算总内存需求
        def calculate_total_memory(param_mem, opt_mem, grad_mem):
            total = param_mem + opt_mem + train_activation + grad_mem + other_memory
            return {
                "model_params": param_mem,
                "optimizer": opt_mem,
                "activation": train_activation,
                "gradients": grad_mem,
                "other": other_memory,
                "total": total
            }
        
        memory_analysis = {
            "fp32": calculate_total_memory(param_memory_fp32, optimizer_memory_fp32, gradient_memory_fp32),
            "fp16": calculate_total_memory(param_memory_fp16, optimizer_memory_fp16, gradient_memory_fp16),
            "max_seq_len": max_seq_len,
            "micro_batch_size": micro_batch_size,
            "activation_per_token_gb": activation_per_token,
            "memory_per_gpu": hardware_config.gpu_memory_gb
        }
        
        return memory_analysis
    
    def calculate_compute_requirements(self, model_config: ModelConfig,
                                     training_config: TrainingConfig,
                                     hardware_config: HardwareConfig) -> Dict:
        # 每步处理的token数
        train_batch_size = training_config.train_batch_size
        max_seq_len = training_config.max_prompt_length + training_config.max_response_length
        tokens_per_step = train_batch_size * max_seq_len
        
        # 估算MFU（Model FLOPs Utilization）
        base_mfu = 0.3  # 基础MFU
        
        # 序列长度影响（长序列降低MFU）
        seq_len_factor = min(1.0, 2048 / max_seq_len)  # 以2048为基准
        
        # 模型大小影响（大模型通常有更高MFU）
        model_size_factor = min(1.5, model_config.params / 7e9)  # 以7B为基准
        
        # 批次大小影响
        batch_size_factor = min(1.2, training_config.ppo_micro_batch_size_per_gpu / 16)  # 以16为基准
        
        # 优化技术影响
        optimization_factor = 1.0
        if training_config.use_fp16:
            optimization_factor *= 1.1
        if training_config.use_gradient_checkpointing:
            optimization_factor *= 0.9  # 梯度检查点略微降低MFU
        if training_config.use_dynamic_bsz:
            optimization_factor *= 1.05
        
        estimated_mfu = base_mfu * seq_len_factor * model_size_factor * batch_size_factor * optimization_factor
        estimated_mfu = max(0.05, min(0.8, estimated_mfu))  # 限制在5%-80%之间
        
        # 实际达到的算力
        actual_tflops = hardware_config.theoretical_tflops * estimated_mfu * hardware_config.num_gpus
        
        # 估算每步时间
        estimated_time_per_step = tokens_per_step / (actual_tflops * 1e12)  # 秒
        
        return {
            "tokens_per_step": tokens_per_step,
            "estimated_mfu": estimated_mfu,
            "actual_tflops": actual_tflops,
            "estimated_time_per_step": estimated_time_per_step,
            "throughput_tokens_per_second": tokens_per_step / estimated_time_per_step,
            "throughput_samples_per_second": train_batch_size / estimated_time_per_step
        }
    
    def estimate_training_time(self, compute_analysis: Dict, 
                             total_samples: int, epochs: int) -> Dict:
        samples_per_step = compute_analysis["throughput_samples_per_second"] * compute_analysis["estimated_time_per_step"]
        total_steps = (total_samples * epochs) / samples_per_step
        
        # 总训练时间（仅计算时间）
        computation_time = total_steps * compute_analysis["estimated_time_per_step"]
        
        # 考虑数据加载、验证等开销
        overhead_factor = 1.3  # 30%开销
        total_training_time = computation_time * overhead_factor
        
        return {
            "total_samples": total_samples,
            "epochs": epochs,
            "total_steps": total_steps,
            "computation_time_hours": computation_time / 3600,
            "total_training_time_hours": total_training_time / 3600,
            "steps_per_epoch": total_steps / epochs
        }
    
    def generate_optimization_recommendations(self, memory_analysis: Dict, 
                                            compute_analysis: Dict,
                                            training_config: TrainingConfig) -> List[str]:
        recommendations = []
        
        # 内存优化建议
        fp32_total = memory_analysis["fp32"]["total"]
        fp16_total = memory_analysis["fp16"]["total"]
        gpu_memory = memory_analysis["memory_per_gpu"]
        
        if fp32_total > gpu_memory:
            recommendations.append("⚠️  FP32模式内存不足！必须启用FP16混合精度训练")
        
        if fp16_total > gpu_memory:
            recommendations.append("⚠️  即使使用FP16，内存仍然不足，建议：")
            recommendations.append("   - 启用参数卸载: param_offload=True")
            recommendations.append("   - 启用优化器卸载: optimizer_offload=True")
            recommendations.append("   - 减少序列长度")
            recommendations.append("   - 减少微批次大小")
        
        # 计算优化建议
        mfu = compute_analysis["estimated_mfu"]
        if mfu < 0.2:
            recommendations.append("📈  MFU较低，建议优化：")
            recommendations.append("   - 使用动态批次大小: use_dynamic_bsz=True")
            recommendations.append("   - 增加微批次大小（如果内存允许）")
            recommendations.append("   - 减少序列长度以提高计算效率")
            recommendations.append("   - 启用FP16混合精度")
        
        # 其他建议
        recommendations.append("🔧  其他优化建议：")
        if not training_config.use_gradient_checkpointing:
            recommendations.append("   - 启用梯度检查点: enable_gradient_checkpointing=True")
        if not training_config.use_fp16:
            recommendations.append("   - 启用FP16: use_fp16=True")
        if not training_config.use_dynamic_bsz:
            recommendations.append("   - 使用动态批次大小: use_dynamic_bsz=True")
        
        return recommendations
    
    def calculate_resources(self, model_type: ModelType, gpu_type: str, 
                           num_gpus: int, training_config: TrainingConfig,
                           total_samples: int = 10000, epochs: int = 15) -> Dict:
        # 获取配置
        model_config = self.get_model_config(model_type)
        hardware_config = self.get_hardware_config(gpu_type, num_gpus)
        
        # 计算内存需求
        memory_analysis = self.calculate_memory_requirements(model_config, training_config, hardware_config)
        
        # 计算计算需求
        compute_analysis = self.calculate_compute_requirements(model_config, training_config, hardware_config)
        
        # 估算训练时间
        time_analysis = self.estimate_training_time(compute_analysis, total_samples, epochs)
        
        # 生成优化建议
        recommendations = self.generate_optimization_recommendations(memory_analysis, compute_analysis, training_config)
        
        return {
            "model_config": {
                "name": model_config.name,
                "params": model_config.params,
                "hidden_size": model_config.hidden_size,
                "num_layers": model_config.num_layers
            },
            "hardware_config": {
                "gpu_type": hardware_config.gpu_type,
                "gpu_memory_gb": hardware_config.gpu_memory_gb,
                "num_gpus": hardware_config.num_gpus,
                "theoretical_tflops": hardware_config.theoretical_tflops
            },
            "training_config": {
                "train_batch_size": training_config.train_batch_size,
                "max_prompt_length": training_config.max_prompt_length,
                "max_response_length": training_config.max_response_length,
                "ppo_micro_batch_size_per_gpu": training_config.ppo_micro_batch_size_per_gpu,
                "use_fp16": training_config.use_fp16,
                "use_gradient_checkpointing": training_config.use_gradient_checkpointing,
                "use_param_offload": training_config.use_param_offload,
                "use_optimizer_offload": training_config.use_optimizer_offload,
                "use_dynamic_bsz": training_config.use_dynamic_bsz
            },
            "memory_analysis": memory_analysis,
            "compute_analysis": compute_analysis,
            "time_analysis": time_analysis,
            "recommendations": recommendations
        }
    
    def print_report(self, analysis: Dict):
        print("=" * 100)
        print("GRPO训练算力资源估算报告")
        print("=" * 100)
        
        print(f"\n📋 模型配置:")
        model = analysis['model_config']
        print(f"   模型: {model['name']}")
        print(f"   参数数量: {model['params']/1e9:.1f}B")
        print(f"   隐藏维度: {model['hidden_size']}")
        print(f"   层数: {model['num_layers']}")
        
        print(f"\n🖥️  硬件配置:")
        hw = analysis['hardware_config']
        print(f"   GPU: {hw['gpu_type']}")
        print(f"   显存: {hw['gpu_memory_gb']}GB per GPU")
        print(f"   理论算力: {hw['theoretical_tflops']} TFLOPS per GPU")
        
        print(f"\n⚙️  训练配置:")
        train = analysis['training_config']
        print(f"   训练批次大小: {train['train_batch_size']}")
        print(f"   最大prompt长度: {train['max_prompt_length']}")
        print(f"   最大响应长度: {train['max_response_length']}")
        print(f"   微批次大小/GPU: {train['ppo_micro_batch_size_per_gpu']}")
        print(f"   FP16: {'✅' if train['use_fp16'] else '❌'}")
        print(f"   梯度检查点: {'✅' if train['use_gradient_checkpointing'] else '❌'}")
        print(f"   参数卸载: {'✅' if train['use_param_offload'] else '❌'}")
        print(f"   优化器卸载: {'✅' if train['use_optimizer_offload'] else '❌'}")
        print(f"   动态批次: {'✅' if train['use_dynamic_bsz'] else '❌'}")
        
        print(f"\n💾 内存需求分析:")
        memory = analysis['memory_analysis']
        print(f"   FP32模式总内存: {memory['fp32']['total']:.1f}GB per GPU")
        print(f"   FP16模式总内存: {memory['fp16']['total']:.1f}GB per GPU")
        print(f"   可用GPU内存: {memory['memory_per_gpu']}GB per GPU")
        
        # 内存状态评估
        fp32_status = "✅" if memory['fp32']['total'] <= memory['memory_per_gpu'] else "❌"
        fp16_status = "✅" if memory['fp16']['total'] <= memory['memory_per_gpu'] else "❌"
        print(f"   FP32内存状态: {fp32_status}")
        print(f"   FP16内存状态: {fp16_status}")
        
        print(f"\n🧮 计算需求分析:")
        compute = analysis['compute_analysis']
        print(f"   每步处理token数: {compute['tokens_per_step']:,}")
        print(f"   估算MFU: {compute['estimated_mfu']*100:.1f}%")
        print(f"   实际算力: {compute['actual_tflops']:.1f} TFLOPS")
        print(f"   估算每步时间: {compute['estimated_time_per_step']*1000:.1f}ms")
        print(f"   吞吐量: {compute['throughput_tokens_per_second']/1000:.1f}K tokens/s")
        print(f"   样本吞吐量: {compute['throughput_samples_per_second']:.1f} samples/s")
        
        print(f"\n⏱️  训练时间估算:")
        time_analysis = analysis['time_analysis']
        print(f"   训练样本数: {time_analysis['total_samples']:,}")
        print(f"   训练轮数: {time_analysis['epochs']}")
        print(f"   总步数: {time_analysis['total_steps']:.0f}")
        print(f"   每轮步数: {time_analysis['steps_per_epoch']:.0f}")
        print(f"   纯计算时间: {time_analysis['computation_time_hours']:.1f}小时")
        print(f"   总训练时间: {time_analysis['total_training_time_hours']:.1f}小时")
        
        print(f"\n💡 优化建议:")
        for i, rec in enumerate(analysis['recommendations'], 1):
            print(f"   {i}. {rec}")
        
        print("\n" + "=" * 100)

def main():
    parser = argparse.ArgumentParser(description="GRPO训练算力资源估算工具")
    parser.add_argument("--model", type=str, default="qwen2.5-7b", 
                       choices=["qwen3-1.7b", "qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b", "qwen2.5-72b"],
                       help="模型类型")
    parser.add_argument("--gpu", type=str, default="A100-80GB",
                       choices=["A100-80GB", "A100-40GB", "H100-80GB", "H100-120GB"],
                       help="GPU类型")
    parser.add_argument("--num-gpus", type=int, default=2, help="GPU数量")
    parser.add_argument("--train-batch-size", type=int, default=128, help="训练批次大小")
    parser.add_argument("--max-prompt-length", type=int, default=10000, help="最大prompt长度")
    parser.add_argument("--max-response-length", type=int, default=1000, help="最大响应长度")
    parser.add_argument("--micro-batch-size", type=int, default=8, help="每GPU微批次大小")
    parser.add_argument("--use-fp16", action="store_true", help="使用FP16")
    parser.add_argument("--use-param-offload", action="store_true", help="使用参数卸载")
    parser.add_argument("--use-optimizer-offload", action="store_true", help="使用优化器卸载")
    parser.add_argument("--use-dynamic-bsz", action="store_true", help="使用动态批次大小")
    parser.add_argument("--total-samples", type=int, default=10000, help="训练样本总数")
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数")
    parser.add_argument("--output", type=str, help="输出JSON文件路径")
    
    args = parser.parse_args()
    
    # 创建计算器
    calculator = GRPOResourceCalculator()
    
    # 创建训练配置
    training_config = TrainingConfig(
        train_batch_size=args.train_batch_size,
        max_prompt_length=args.max_prompt_length,
        max_response_length=args.max_response_length,
        ppo_micro_batch_size_per_gpu=args.micro_batch_size,
        use_fp16=args.use_fp16,
        use_param_offload=args.use_param_offload,
        use_optimizer_offload=args.use_optimizer_offload,
        use_dynamic_bsz=args.use_dynamic_bsz
    )
    
    # 计算资源需求
    model_type = ModelType(args.model)
    analysis = calculator.calculate_resources(
        model_type=model_type,
        gpu_type=args.gpu,
        num_gpus=args.num_gpus,
        training_config=training_config,
        total_samples=args.total_samples,
        epochs=args.epochs
    )
    
    # 打印报告
    calculator.print_report(analysis)
    
    # 保存到文件
    if args.output:
        with open(args.output, "w") as f:
            json.dump(analysis, f, indent=2, default=str)
        print(f"\n📄 详细报告已保存到: {args.output}")

if __name__ == "__main__":
    main()
