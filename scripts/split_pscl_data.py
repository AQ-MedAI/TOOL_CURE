#!/usr/bin/env python3
"""
PSCL Data Splitting Script

This script implements Proficiency-Scaled Curriculum Learning (PSCL) data splitting
as described in TOOL-CURE paper Section 3.2.

It evaluates all training samples on the initial model and splits them into:
- D_easy: Samples with reward_sum >= threshold (default: -1.5)
- D_hard: Samples with reward_sum < threshold

Usage:
    python split_pscl_data.py \
        --data_path train.parquet \
        --model_path Qwen/Qwen2.5-7B-Instruct \
        --output_dir ./split_data \
        --threshold -1.5 \
        --n_samples 5 \
        --batch_size 32
"""

import argparse
import json
import os
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import Dataset, DataLoader

# Import TOOL-CURE reward function
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from toolcure.core.reward_score.rlla_intent import compute_score


class ToolSelectionDataset(Dataset):
    """Dataset for tool selection evaluation."""
    
    def __init__(self, df, tokenizer, max_length=2048):
        self.df = df
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        prompt = row['prompt']
        
        # Tokenize prompt
        encoding = self.tokenizer(
            prompt,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Get ground truth
        if isinstance(row.get('reward_model'), dict):
            ground_truth = row['reward_model'].get('ground_truth', '')
        else:
            ground_truth = row.get('ground_truth', '')
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'ground_truth': ground_truth,
            'idx': idx
        }


def generate_rollouts(model, tokenizer, prompts, n_samples=5, temperature=1.0, max_new_tokens=256):
    """
    Generate multiple rollouts for each prompt.
    
    Args:
        model: Language model
        tokenizer: Tokenizer
        prompts: List of prompt strings
        n_samples: Number of rollouts per prompt
        temperature: Sampling temperature
        max_new_tokens: Maximum tokens to generate
        
    Returns:
        List of generated responses for each prompt
    """
    model.eval()
    all_responses = []
    
    with torch.no_grad():
        for prompt in tqdm(prompts, desc="Generating rollouts"):
            prompt_responses = []
            
            # Tokenize prompt
            inputs = tokenizer(prompt, return_tensors='pt', padding=True)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            # Generate n_samples responses
            for _ in range(n_samples):
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
                
                # Decode response (only the generated part)
                generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
                response = tokenizer.decode(generated_ids, skip_special_tokens=True)
                prompt_responses.append(response)
            
            all_responses.append(prompt_responses)
    
    return all_responses


def evaluate_samples(model, tokenizer, dataset, n_samples=5, batch_size=32):
    """
    Evaluate all samples by generating rollouts and computing reward sums.
    
    Args:
        model: Language model
        tokenizer: Tokenizer
        dataset: ToolSelectionDataset
        n_samples: Number of rollouts per sample
        batch_size: Batch size for data loading
        
    Returns:
        List of reward sums for each sample
    """
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    all_reward_sums = []
    all_prompts = []
    all_ground_truths = []
    
    # Collect all prompts and ground truths
    for batch in dataloader:
        prompts = []
        ground_truths = []
        indices = batch['idx'].tolist()
        
        for idx in indices:
            row = dataset.df.iloc[idx]
            prompts.append(row['prompt'])
            
            if isinstance(row.get('reward_model'), dict):
                ground_truth = row['reward_model'].get('ground_truth', '')
            else:
                ground_truth = row.get('ground_truth', '')
            ground_truths.append(ground_truth)
        
        all_prompts.extend(prompts)
        all_ground_truths.extend(ground_truths)
    
    # Generate rollouts for all prompts
    print(f"Generating {n_samples} rollouts for {len(all_prompts)} samples...")
    all_responses = generate_rollouts(model, tokenizer, all_prompts, n_samples=n_samples)
    
    # Compute reward sums
    print("Computing reward sums...")
    for i, (prompt_responses, ground_truth) in enumerate(tqdm(zip(all_responses, all_ground_truths), total=len(all_prompts))):
        reward_sum = 0.0
        
        for response in prompt_responses:
            score_dict = compute_score(response, ground_truth)
            reward_sum += score_dict['score']
        
        all_reward_sums.append(reward_sum)
    
    return all_reward_sums


def split_data(df, reward_sums, threshold=-1.5):
    """
    Split data into D_easy and D_hard based on reward sums.
    
    Args:
        df: DataFrame with training data
        reward_sums: List of reward sums for each sample
        threshold: Threshold for splitting (default: -1.5)
        
    Returns:
        tuple: (df_easy, df_hard)
    """
    df = df.copy()
    df['reward_sum'] = reward_sums
    
    # Split based on threshold
    df_easy = df[df['reward_sum'] >= threshold].copy()
    df_hard = df[df['reward_sum'] < threshold].copy()
    
    # Remove reward_sum column before saving
    df_easy = df_easy.drop(columns=['reward_sum'])
    df_hard = df_hard.drop(columns=['reward_sum'])
    
    return df_easy, df_hard


def main():
    parser = argparse.ArgumentParser(description='Split data for PSCL training')
    parser.add_argument('--data_path', type=str, required=True, help='Path to training data (parquet)')
    parser.add_argument('--model_path', type=str, required=True, help='Path to initial model')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for split data')
    parser.add_argument('--threshold', type=float, default=-1.5, help='Threshold for splitting (default: -1.5)')
    parser.add_argument('--n_samples', type=int, default=5, help='Number of rollouts per sample (default: 5)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for evaluation (default: 32)')
    parser.add_argument('--max_length', type=int, default=2048, help='Max sequence length (default: 2048)')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use (default: cuda)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    print(f"Loading data from {args.data_path}...")
    df = pd.read_parquet(args.data_path)
    print(f"Loaded {len(df)} samples")
    
    # Load model and tokenizer
    print(f"Loading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        device_map=args.device,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create dataset
    dataset = ToolSelectionDataset(df, tokenizer, max_length=args.max_length)
    
    # Evaluate all samples
    reward_sums = evaluate_samples(
        model, tokenizer, dataset,
        n_samples=args.n_samples,
        batch_size=args.batch_size
    )
    
    # Split data
    print(f"Splitting data with threshold {args.threshold}...")
    df_easy, df_hard = split_data(df, reward_sums, threshold=args.threshold)
    
    print(f"D_easy: {len(df_easy)} samples (reward_sum >= {args.threshold})")
    print(f"D_hard: {len(df_hard)} samples (reward_sum < {args.threshold})")
    
    # Save split data
    easy_path = os.path.join(args.output_dir, 'train_easy.parquet')
    hard_path = os.path.join(args.output_dir, 'train_hard.parquet')
    
    df_easy.to_parquet(easy_path, index=False)
    df_hard.to_parquet(hard_path, index=False)
    
    print(f"Saved D_easy to {easy_path}")
    print(f"Saved D_hard to {hard_path}")
    
    # Save reward sums for reference
    reward_sums_path = os.path.join(args.output_dir, 'reward_sums.json')
    with open(reward_sums_path, 'w') as f:
        json.dump(reward_sums, f)
    print(f"Saved reward sums to {reward_sums_path}")


if __name__ == '__main__':
    main()

