#!/usr/bin/env python3
"""
测试脚本：验证训练代码能否正确识别数据集切分
"""
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from kuavo_train.train_policy import get_episodes_from_split, parse_split_range


def test_split_recognition(dataset_root: str):
    """测试数据集切分识别"""
    print(f"🔍 测试数据集切分识别: {dataset_root}")
    print("-" * 60)
    
    # 加载数据集元数据
    try:
        # 从路径中提取repo_id（假设路径格式为 .../lerobot）
        dataset_path = Path(dataset_root)
        if dataset_path.name == "lerobot":
            repo_id = f"lerobot/{dataset_path.parent.name}"
        else:
            repo_id = f"lerobot/{dataset_path.name}"
        
        print(f"📁 数据集路径: {dataset_root}")
        print(f"📦 Repo ID: {repo_id}")
        
        dataset_metadata = LeRobotDatasetMetadata(repo_id, root=str(dataset_path.parent))
        
        # 检查splits信息
        splits_info = dataset_metadata.info.get("splits", {})
        print(f"\n📊 Splits信息: {splits_info}")
        
        # 获取训练集和验证集
        train_episodes = get_episodes_from_split(dataset_metadata, "train")
        val_episodes = get_episodes_from_split(dataset_metadata, "val")
        
        print(f"\n✅ 训练集识别结果:")
        if train_episodes is None:
            print("   ⚠️  未找到训练集split")
        else:
            print(f"   ✓ 找到训练集: {len(train_episodes)} episodes")
            print(f"   ✓ Episode范围: {train_episodes[0]} 到 {train_episodes[-1]}")
        
        print(f"\n✅ 验证集识别结果:")
        if val_episodes is None:
            print("   ⚠️  未找到验证集split")
        else:
            print(f"   ✓ 找到验证集: {len(val_episodes)} episodes")
            print(f"   ✓ Episode范围: {val_episodes[0]} 到 {val_episodes[-1]}")
        
        # 验证总数
        total_episodes = dataset_metadata.total_episodes
        print(f"\n📈 统计信息:")
        print(f"   总episodes: {total_episodes}")
        if train_episodes and val_episodes:
            train_count = len(train_episodes)
            val_count = len(val_episodes)
            print(f"   训练集: {train_count} ({train_count/total_episodes*100:.1f}%)")
            print(f"   验证集: {val_count} ({val_count/total_episodes*100:.1f}%)")
            print(f"   合计: {train_count + val_count} (应该等于 {total_episodes})")
            
            if train_count + val_count == total_episodes:
                print("   ✅ 切分正确！")
            else:
                print("   ⚠️  警告：训练集+验证集数量不等于总episodes数")
        
        return True
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="测试数据集切分识别")
    parser.add_argument("--dataset_root", type=str, required=True, 
                       help="数据集根目录（包含meta/info.json的目录）")
    
    args = parser.parse_args()
    success = test_split_recognition(args.dataset_root)
    sys.exit(0 if success else 1)




