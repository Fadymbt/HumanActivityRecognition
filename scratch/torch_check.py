import torch

x = torch.randn(32, 6, 50)  # 32 windows, 6 channels, 50 samples
conv = torch.nn.Conv1d(6, 16, kernel_size=5)
print(torch.__version__, conv(x).shape)  # expect torch.Size([32, 16, 46])
