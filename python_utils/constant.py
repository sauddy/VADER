import torch

# def get_device():
#     has_gpu = torch.cuda.is_available()
#     has_mps = torch.backends.mps.is_built()

#     device = (
#         "mps"
#         if has_mps
#         else "cuda:0" if has_gpu else "cpu"
#     )

#     print(f"GPU Availability      : {'AVAILABLE' if has_gpu else 'NOT AVAILABLE'}")
#     print(f"MPS (Apple Metal)     : {'AVAILABLE' if has_mps else 'NOT AVAILABLE'}")
#     print(f"Target Device         : {device}")

#     return device

## Device Configuration
has_gpu = torch.cuda.is_available()
has_mps = torch.backends.mps.is_built()
device = (
    "mps"
    if torch.backends.mps.is_built()
    else "cuda:0" if torch.cuda.is_available() else "cpu"
)
