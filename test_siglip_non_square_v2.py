#!/usr/bin/env python3
"""
测试SmolVLM的vision_model是否支持非正方形图像输入
基于配置文件和代码分析
"""
import json
from pathlib import Path

print("=" * 60)
print("分析 SmolVLM Vision Model 对非正方形输入的支持")
print("=" * 60)

# 检查配置文件
config_path = Path("./third_party/SmolVLM2-500M-Video-Instruct/config.json")
preprocessor_path = Path("./third_party/SmolVLM2-500M-Video-Instruct/preprocessor_config.json")

print("\n1. 检查配置文件...")

if config_path.exists():
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    print("✅ config.json 找到")
    
    # 查找vision相关配置
    if 'vision_config' in config:
        vision_config = config['vision_config']
        print(f"\n   Vision配置:")
        print(f"   - image_size: {vision_config.get('image_size', 'N/A')}")
        print(f"   - max_image_size: {vision_config.get('max_image_size', 'N/A')}")
        print(f"   - size: {vision_config.get('size', 'N/A')}")
        print(f"   - patch_size: {vision_config.get('patch_size', 'N/A')}")
    else:
        print("   ⚠️  未找到vision_config，检查顶层配置...")
        print(f"   - image_size: {config.get('image_size', 'N/A')}")
        print(f"   - max_image_size: {config.get('max_image_size', 'N/A')}")
else:
    print("❌ config.json 未找到")

if preprocessor_path.exists():
    with open(preprocessor_path, 'r') as f:
        preprocessor_config = json.load(f)
    
    print("\n✅ preprocessor_config.json 找到")
    print(f"\n   图像处理器配置:")
    print(f"   - max_image_size: {preprocessor_config.get('max_image_size', 'N/A')}")
    print(f"   - size: {preprocessor_config.get('size', 'N/A')}")
    print(f"   - do_resize: {preprocessor_config.get('do_resize', 'N/A')}")
    print(f"   - do_pad: {preprocessor_config.get('do_pad', 'N/A')}")
    
    # 关键信息
    max_size = preprocessor_config.get('max_image_size', {})
    if isinstance(max_size, dict) and 'longest_edge' in max_size:
        print(f"\n   🔍 关键发现:")
        print(f"   - 使用 'longest_edge' 策略: {max_size['longest_edge']}")
        print(f"   - 这意味着图像会按最长边resize，保持纵横比")
        print(f"   - 然后padding到固定尺寸")
else:
    print("❌ preprocessor_config.json 未找到")

# 检查代码实现
print("\n2. 检查代码实现...")

code_path = Path("./third_party/lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py")
if code_path.exists():
    with open(code_path, 'r') as f:
        code = f.read()
    
    # 查找resize_with_pad的使用
    if 'resize_with_pad' in code:
        print("✅ 找到 resize_with_pad 函数")
        
        # 查找函数定义
        if 'def resize_with_pad' in code:
            print("   - 函数定义存在")
            # 提取函数逻辑
            start_idx = code.find('def resize_with_pad')
            if start_idx != -1:
                # 找到函数体
                lines = code[start_idx:start_idx+500].split('\n')
                print("\n   函数逻辑:")
                for i, line in enumerate(lines[:20], 1):
                    if 'ratio' in line or 'resize' in line.lower() or 'pad' in line.lower():
                        print(f"   {i:2d}: {line.strip()}")
    
    # 查找prepare_images
    if 'def prepare_images' in code:
        print("\n✅ 找到 prepare_images 函数")
        start_idx = code.find('def prepare_images')
        if start_idx != -1:
            lines = code[start_idx:start_idx+300].split('\n')
            print("\n   关键代码:")
            for i, line in enumerate(lines[:25], 1):
                if 'resize' in line.lower() or 'pad' in line.lower() or '512' in line:
                    print(f"   {i:2d}: {line.strip()}")

# 分析结论
print("\n" + "=" * 60)
print("分析结论")
print("=" * 60)

print("""
基于配置文件和代码分析：

1. **配置层面**：
   - preprocessor_config.json 显示使用 "longest_edge": 512 策略
   - 这意味着图像处理器理论上支持非正方形输入
   - 图像会按最长边resize到512，保持纵横比，然后padding

2. **代码实现层面**：
   - resize_with_pad 函数会：
     a) 计算缩放比例：ratio = max(width/512, height/512)
     b) 按比例resize图像（保持纵横比）
     c) 在左上角padding到512x512
   
3. **Vision Model层面**：
   - 从配置看，vision model使用patch-based架构（patch_size=16）
   - Patch-based模型通常可以处理不同尺寸的输入
   - 但最终输入到vision_model的已经是512x512的正方形

4. **关键问题**：
   - 当前实现：resize_with_pad 强制输出512x512正方形
   - 即使底层支持非正方形，当前代码也不会利用这个特性
   - 需要修改代码才能测试非正方形输入

5. **测试建议**：
   - 修改 resize_with_pad 函数，允许输出非正方形
   - 或者直接修改 prepare_images，跳过padding步骤
   - 测试 vision_model 是否能接受非正方形输入
""")

print("\n" + "=" * 60)
print("建议的测试方法")
print("=" * 60)

print("""
要真正测试是否支持非正方形输入，需要：

1. 修改 modeling_smolvla.py 中的 prepare_images 函数
2. 临时跳过 padding 步骤，直接使用resize后的非正方形图像
3. 观察 vision_model.forward() 是否报错

如果vision_model支持非正方形输入，理论上：
- 输入 (B, 3, 512, 384) 应该可以工作
- 输出序列长度会根据输入尺寸变化
- 不会报尺寸相关的错误

如果vision_model不支持非正方形输入：
- 会报 RuntimeError，提示尺寸不匹配
- 或者要求固定尺寸输入
""")

print("\n测试脚本分析完成！")




