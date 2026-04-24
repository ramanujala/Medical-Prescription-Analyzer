import torch
import cv2

print("=== GPU Diagnostic Tool ===")

# 1. Check PyTorch CUDA
cuda_available = torch.cuda.is_available()
print(f"PyTorch CUDA Available: {'✅ YES' if cuda_available else '❌ NO (Running on CPU)'}")

if cuda_available:
    print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
    print(f"Memory allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
else:
    print("TIP: If you have an NVIDIA GPU, run: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")

# 2. Check OpenCV GPU (Optional for some ops)
build_info = cv2.getBuildInformation()
if "CUDA" in build_info and "YES" in build_info.split("CUDA")[1].split("\n")[0]:
    print("OpenCV CUDA Support: ✅ YES")
else:
    print("OpenCV CUDA Support: ℹ️ No (Not usually required for this project)")

print("==========================")
