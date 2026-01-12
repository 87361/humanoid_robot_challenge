#!/usr/bin/env python3
"""
测试SmolVLM的vision_model是否支持非正方形图像输入
"""
import torch
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 60)
print("测试 SmolVLM Vision Model 对非正方形输入的支持")
print("=" * 60)

try:
    from transformers import AutoModelForImageTextToText, AutoConfig
    print("✅ transformers库导入成功")
except ImportError as e:
    print(f"❌ 无法导入transformers: {e}")
    print("请安装: pip install transformers")
    sys.exit(1)

# 模型路径
model_id = "./third_party/SmolVLM2-500M-Video-Instruct"

print(f"\n📦 加载模型: {model_id}")
try:
    # 尝试加载模型
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    print("✅ 模型加载成功")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    print("\n尝试使用AutoConfig检查配置...")
    try:
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        print(f"✅ 配置加载成功")
        print(f"   Vision config: {getattr(config, 'vision_config', 'Not found')}")
    except Exception as e2:
        print(f"❌ 配置加载也失败: {e2}")
        sys.exit(1)
    sys.exit(1)

# 获取vision_model - 需要检查SmolVLM的结构
print(f"✅ 模型类型: {type(model)}")
print(f"   模型属性: {dir(model)[:10]}...")

# 尝试不同的访问方式
vision_model = None
if hasattr(model, 'vision_model'):
    vision_model = model.vision_model
elif hasattr(model, 'model') and hasattr(model.model, 'vision_model'):
    vision_model = model.model.vision_model
elif hasattr(model, 'get_vlm_model'):
    vlm_model = model.get_vlm_model()
    if hasattr(vlm_model, 'vision_model'):
        vision_model = vlm_model.vision_model

if vision_model is None:
    print("❌ 无法找到vision_model，尝试直接使用model进行测试")
    vision_model = model  # 使用整个模型
else:
    print(f"✅ Vision model获取成功")
    print(f"   Vision model type: {type(vision_model)}")

# 测试用例
test_cases = [
    {
        "name": "正方形输入 (512x512)",
        "shape": (1, 3, 512, 512),
        "expected": True
    },
    {
        "name": "非正方形输入 (512x384) - 4:3比例",
        "shape": (1, 3, 512, 384),
        "expected": None  # 未知
    },
    {
        "name": "非正方形输入 (640x480) - 4:3比例",
        "shape": (1, 3, 640, 480),
        "expected": None  # 未知
    },
    {
        "name": "非正方形输入 (384x512) - 3:4比例",
        "shape": (1, 3, 384, 512),
        "expected": None  # 未知
    },
]

print("\n" + "=" * 60)
print("开始测试不同尺寸的输入...")
print("=" * 60)

results = []

for i, test_case in enumerate(test_cases, 1):
    print(f"\n测试 {i}/{len(test_cases)}: {test_case['name']}")
    print(f"  输入形状: {test_case['shape']}")
    
    try:
        # 创建测试图像
        test_image = torch.randn(*test_case['shape'], dtype=torch.float16)
        
        # 移动到正确的设备
        device = next(vision_model.parameters()).device
        test_image = test_image.to(device)
        
        print(f"  设备: {device}")
        print(f"  数据类型: {test_image.dtype}")
        
        # 测试forward
        with torch.no_grad():
            output = vision_model(
                pixel_values=test_image,
                patch_attention_mask=None
            )
        
        # 检查输出
        if hasattr(output, 'last_hidden_state'):
            hidden_state = output.last_hidden_state
            print(f"  ✅ 成功！")
            print(f"  输出形状: {hidden_state.shape}")
            print(f"  输出序列长度: {hidden_state.shape[1]}")
            results.append({
                "test": test_case['name'],
                "status": "✅ 成功",
                "input_shape": test_case['shape'],
                "output_shape": hidden_state.shape
            })
        else:
            print(f"  ⚠️  输出格式异常: {output}")
            results.append({
                "test": test_case['name'],
                "status": "⚠️  输出格式异常",
                "input_shape": test_case['shape'],
                "output": str(output)
            })
            
    except RuntimeError as e:
        error_msg = str(e)
        print(f"  ❌ 失败: {error_msg}")
        
        # 检查是否是尺寸相关的错误
        if "size" in error_msg.lower() or "shape" in error_msg.lower() or "dimension" in error_msg.lower():
            print(f"  💡 这可能是尺寸不兼容的错误")
            results.append({
                "test": test_case['name'],
                "status": "❌ 尺寸不兼容",
                "input_shape": test_case['shape'],
                "error": error_msg
            })
        else:
            results.append({
                "test": test_case['name'],
                "status": "❌ 其他错误",
                "input_shape": test_case['shape'],
                "error": error_msg
            })
            
    except Exception as e:
        print(f"  ❌ 意外错误: {e}")
        import traceback
        traceback.print_exc()
        results.append({
            "test": test_case['name'],
            "status": "❌ 意外错误",
            "input_shape": test_case['shape'],
            "error": str(e)
        })

# 总结
print("\n" + "=" * 60)
print("测试结果总结")
print("=" * 60)

for result in results:
    print(f"\n{result['test']}")
    print(f"  状态: {result['status']}")
    if 'output_shape' in result:
        print(f"  输出形状: {result['output_shape']}")
    if 'error' in result:
        print(f"  错误: {result['error'][:100]}...")

# 结论
print("\n" + "=" * 60)
print("结论")
print("=" * 60)

square_success = any("512x512" in r['test'] and "成功" in r['status'] for r in results)
non_square_success = any("非正方形" in r['test'] and "成功" in r['status'] for r in results)

if square_success:
    print("✅ 正方形输入 (512x512): 支持")
else:
    print("❌ 正方形输入 (512x512): 不支持（这很奇怪）")

if non_square_success:
    print("✅ 非正方形输入: 支持！")
    print("💡 建议: 可以尝试使用非正方形输入，如 [512, 384] 或 [640, 480]")
    print("   这样可以减少padding区域，提高定位精度")
else:
    print("❌ 非正方形输入: 不支持")
    print("💡 建议: 保持使用 [512, 512] 的正方形输入")

print("\n测试完成！")

