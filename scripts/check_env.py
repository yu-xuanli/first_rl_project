import ray
import torch
import vllm
import os

def verify_environment():
    print("="*50)
    print("🚀 开始验证大模型强化学习平台地基...")
    print("="*50)

    # 1. 验证 PyTorch 与 GPU
    print(f"\n核心组件 1: PyTorch & CUDA")
    cuda_available = torch.cuda.is_available()
    print(f"✅ PyTorch 版本: {torch.__version__}")
    print(f"✅ GPU 是否可用: {cuda_available}")
    
    if cuda_available:
        device_count = torch.cuda.device_count()
        device_name = torch.cuda.get_device_name(0)
        print(f"✅ 检测到 GPU 数量: {device_count}")
        print(f"✅ GPU 型号: {device_name} (期待值: NVIDIA A40)")
        # 验证显存
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✅ 显存总量: {total_mem:.2f} GB")
    else:
        print("❌ 错误：PyTorch 无法识别 GPU，请检查驱动或 torch 版本的 CUDA 匹配情况！")

    # 2. 验证 Ray 及其 Dashboard
    print(f"\n核心组件 2: Ray 分布式内核")
    try:
        # 如果你之前没启动 ray start，这里会自动在本地启动一个单机集群
        if not ray.is_initialized():
            ray.init()
        
        resources = ray.cluster_resources()
        print(f"✅ Ray 版本: {ray.__version__}")
        print(f"✅ Ray 识别到的 GPU 总数: {resources.get('GPU', 0)}")
        print(f"🔗 Ray Dashboard 地址: {ray.get_dashboard_url() or '未开启 (请确保安装了 [default] 后缀)'}")
    except Exception as e:
        print(f"❌ Ray 初始化失败: {e}")

    # 3. 验证 vLLM 引擎
    print(f"\n核心组件 3: vLLM 推理引擎")
    try:
        print(f"✅ vLLM 版本: {vllm.__version__}")
        # 尝试检查 vLLM 是否能识别到显卡的 CUDA 能力
        # 注意：这里不加载模型，只检查后端
        from vllm.model_executor.parallel_utils.parallel_state import initialize_model_parallel
        print(f"✅ vLLM 依赖环境检查通过")
    except Exception as e:
        print(f"❌ vLLM 导入或环境检查失败: {e}")

    print("\n" + "="*50)
    if cuda_available and ray.is_initialized():
        print("🎉 恭喜！地基搭建完毕。你可以开始第 3 天的任务：verl 数据集转换。")
    else:
        print("⚠️ 检查未完全通过，请根据上方红叉提示排查。")
    print("="*50)

if __name__ == "__main__":
    verify_environment()