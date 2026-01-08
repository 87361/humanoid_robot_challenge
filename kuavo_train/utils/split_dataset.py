#!/usr/bin/env python3
"""
数据集切分工具：修改数据集info.json中的splits字段，添加训练集和验证集切分
"""
import json
from pathlib import Path
from typing import Literal


def parse_split_range(split_str: str) -> list[int]:
    """
    解析splits字符串，例如 "0:480" -> [0, 1, 2, ..., 479]
    
    Args:
        split_str: 格式为 "start:end" 的字符串
        
    Returns:
        episode索引列表
    """
    start, end = map(int, split_str.split(':'))
    return list(range(start, end))


def split_dataset_info(
    dataset_root: str | Path,
    train_ratio: float = 0.8,
    split_method: Literal["sequential", "random"] = "sequential",
    seed: int = 42,
):
    """
    修改数据集info.json中的splits字段，添加训练集和验证集切分
    
    Args:
        dataset_root: 数据集根目录（包含meta/info.json的目录）
        train_ratio: 训练集比例，默认0.8（80%训练，20%验证）
        split_method: 切分方法，"sequential"按顺序切分，"random"随机切分
        seed: 随机种子（仅random模式使用）
        
    Returns:
        (train_episodes, val_episodes): 训练集和验证集的episode索引列表
    """
    dataset_root = Path(dataset_root)
    info_path = dataset_root / "meta" / "info.json"
    
    if not info_path.exists():
        raise FileNotFoundError(f"找不到info.json文件: {info_path}")
    
    # 读取info.json
    with open(info_path, 'r', encoding='utf-8') as f:
        info = json.load(f)
    
    total_episodes = info["total_episodes"]
    
    if total_episodes == 0:
        raise ValueError(f"数据集没有episodes，无法切分")
    
    if split_method == "sequential":
        # 顺序切分：前train_ratio用于训练，剩余用于验证
        train_end = int(total_episodes * train_ratio)
        train_episodes = list(range(0, train_end))
        val_episodes = list(range(train_end, total_episodes))
    else:
        # 随机切分
        import numpy as np
        np.random.seed(seed)
        all_episodes = np.arange(total_episodes)
        np.random.shuffle(all_episodes)
        train_end = int(total_episodes * train_ratio)
        train_episodes = sorted(all_episodes[:train_end].tolist())
        val_episodes = sorted(all_episodes[train_end:].tolist())
    
    # 更新splits字段
    if train_episodes:
        train_split_str = f"{train_episodes[0]}:{train_episodes[-1]+1}"
    else:
        train_split_str = "0:0"
    
    if val_episodes:
        val_split_str = f"{val_episodes[0]}:{val_episodes[-1]+1}"
    else:
        val_split_str = "0:0"
    
    info["splits"] = {
        "train": train_split_str,
        "val": val_split_str
    }
    
    # 保存修改后的info.json
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=4, ensure_ascii=False)
    
    print(f"✅ 数据集切分完成:")
    print(f"   总episodes: {total_episodes}")
    print(f"   训练集: {len(train_episodes)} episodes ({train_split_str})")
    print(f"   验证集: {len(val_episodes)} episodes ({val_split_str})")
    if total_episodes > 0:
        print(f"   切分比例: {len(train_episodes)/total_episodes:.1%} / {len(val_episodes)/total_episodes:.1%}")
    
    return train_episodes, val_episodes


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="切分数据集为训练集和验证集")
    parser.add_argument("--dataset_root", type=str, required=True, help="数据集根目录")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="训练集比例 (默认: 0.8)")
    parser.add_argument("--split_method", type=str, default="sequential", 
                       choices=["sequential", "random"], help="切分方法: sequential(顺序) 或 random(随机)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (仅random模式使用)")
    
    args = parser.parse_args()
    split_dataset_info(args.dataset_root, args.train_ratio, args.split_method, args.seed)

