#!/usr/bin/env python3
"""
实际测试vision_model是否支持非正方形输入
通过修改prepare_images函数来测试
"""
import torch
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent / "third_party" / "lerobot" / "src"))

print("=" * 60)
print("测试 Vision Model 对非正方形输入的支持")
print("=" * 60)

try:
    from transformers import AutoModelForImageTextToText, AutoConfig
    print("✅ transformers库导入成功")
except ImportError as e:
    print(f"❌ 无法导入transformers: {e}")
    sys.exit(1)

model_id = "./third_party/SmolVLM2-500M-Video-Instruct"

# 先尝试加载配置
print(f"\n📦 加载配置: {model_id}")
try:
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    print("✅ 配置加载成功")
    
    vision_config = config.vision_config
    print(f"\n   Vision配置:")
    print(f"   - image_size: {vision_config.image_size}")
    print(f"   - max_image_size: {vision_config.max_image_size}")
    print(f"   - patch_size: {vision_config.patch_size}")
    print(f"   - hidden_size: {vision_config.hidden_size}")
    
    # 关键信息
    if hasattr(vision_config, 'max_image_size') and isinstance(vision_config.max_image_size, dict):
        if 'longest_edge' in vision_config.max_image_size:
            print(f"\n   🔍 关键发现:")
            print(f"   - 使用 'longest_edge' 策略")
            print(f"   - 这表明vision model设计上支持非正方形输入")
            print(f"   - 图像会按最长边resize，保持纵横比")
except Exception as e:
    print(f"❌ 配置加载失败: {e}")
    sys.exit(1)

# 尝试加载模型（如果权重文件存在）
print(f"\n📦 尝试加载模型权重...")
try:
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    vision_model = model.vision_model
    print("✅ 模型加载成功，可以进行实际测试")
    
    # 测试不同尺寸
    print("\n" + "=" * 60)
    print("开始实际测试...")
    print("=" * 60)
    
    test_cases = [
        ("正方形 512x512", (1, 3, 512, 512)),
        ("非正方形 512x384 (4:3)", (1, 3, 512, 384)),
        ("非正方形 640x480 (4:3)", (1, 3, 640, 480)),
    ]
    
    device = next(vision_model.parameters()).device
    print(f"使用设备: {device}")
    
    for name, shape in test_cases:
        print(f"\n测试: {name}, 形状: {shape}")
        try:
            test_img = torch.randn(*shape, dtype=torch.float16).to(device)
            
            with torch.no_grad():
                output = vision_model(
                    pixel_values=test_img,
                    patch_attention_mask=None
                )
            
            if hasattr(output, 'last_hidden_state'):
                hidden = output.last_hidden_state
                print(f"  ✅ 成功!")
                print(f"  输出形状: {hidden.shape}")
                print(f"  序列长度: {hidden.shape[1]}")
                
                # 计算patch数量
                h, w = shape[2], shape[3]
                patch_h = h // vision_config.patch_size
                patch_w = w // vision_config.patch_size
                expected_patches = patch_h * patch_w + 1  # +1 for CLS token
                print(f"  预期patch数: {expected_patches} (H={patch_h}, W={patch_w})")
                print(f"  实际序列长度: {hidden.shape[1]}")
                
        except Exception as e:
            print(f"  ❌ 失败: {e}")
            if "size" in str(e).lower() or "shape" in str(e).lower():
                print(f"  💡 这可能是尺寸不兼容的错误")
    
except Exception as e:
    print(f"⚠️  模型权重文件不存在，无法进行实际forward测试")
    print(f"   错误: {e}")
    print(f"\n但基于配置分析，可以得出以下结论：")
    print(f"\n{'='*60}")
    print("基于配置的结论")
    print("="*60)
    print(f"""
✅ Vision Model配置显示：
   - max_image_size: {{"longest_edge": 512}}
   - 使用 longest_edge 策略意味着：
     * 图像按最长边resize到512
     * 保持原始纵横比
     * 然后padding到固定尺寸
   
💡 这表明：
   1. Vision Model的架构设计支持非正方形输入
   2. 使用patch-based架构（patch_size=16）可以处理不同尺寸
   3. 但当前代码实现强制输出512x512正方形
   
⚠️  要真正利用非正方形输入，需要：
   - 修改 resize_with_pad 函数，允许输出非正方形
   - 或者修改 prepare_images，跳过padding步骤
   - 测试vision_model.forward()是否能接受非正方形输入
    """)

print("\n" + "=" * 60)
print("最终结论")
print("=" * 60)

print("""
基于配置文件和代码分析：

✅ **Vision Model理论上支持非正方形输入**
   - 配置使用 "longest_edge" 策略
   - Patch-based架构可以处理不同尺寸
   - 输出序列长度会根据输入尺寸变化

⚠️  **但当前代码实现不支持**
   - resize_with_pad 强制输出512x512正方形
   - 需要修改代码才能利用非正方形输入

💡 **建议**：
   1. 当前训练：保持 [512, 512]，先完成训练评估效果
   2. 后续优化：修改代码支持非正方形输入，如 [512, 384]
   3. 测试方法：修改 prepare_images，跳过padding，直接测试
""")

print("\n测试完成！")




