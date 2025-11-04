import torch
import torch.nn as nn


def _feature_stream(in_channels: int) -> nn.Sequential:
	return nn.Sequential(
		nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
		nn.ReLU(inplace=True),
		nn.Conv2d(32, 32, kernel_size=3, padding=1),
		nn.ReLU(inplace=True),
		nn.MaxPool2d(kernel_size=2, stride=2),
		nn.Conv2d(32, 64, kernel_size=3, padding=1),
		nn.ReLU(inplace=True),
		nn.Conv2d(64, 64, kernel_size=3, padding=1),
		nn.ReLU(inplace=True),
		nn.AdaptiveAvgPool2d((1, 1))
	)


class MultiModalCNN(nn.Module):
	def __init__(self, num_classes: int):
		super().__init__()
		# Streams: PRNU (3-ch), Edges (1-ch), CFA residual (1-ch), Lens shading map (1-ch)
		self.prnu_stream = _feature_stream(3)
		self.edge_stream = _feature_stream(1)
		self.cfa_stream = _feature_stream(1)
		self.lens_stream = _feature_stream(1)

		# Each stream outputs 64 channels pooled to 1x1 -> 64 dims
		per_stream_dim = 64
		total_dim = per_stream_dim * 4

		self.fusion = nn.Sequential(
			nn.Linear(total_dim, 256),
			nn.ReLU(inplace=True),
			nn.Dropout(p=0.3),
			nn.Linear(256, 128),
			nn.ReLU(inplace=True),
			nn.Dropout(p=0.2),
			nn.Linear(128, num_classes)
		)

	def forward(self, prnu: torch.Tensor, edges: torch.Tensor, cfa: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
		f1 = self.prnu_stream(prnu).flatten(1)
		f2 = self.edge_stream(edges).flatten(1)
		f4 = self.cfa_stream(cfa).flatten(1)
		f5 = self.lens_stream(lens).flatten(1)
		fused = torch.cat([f1, f2, f4, f5], dim=1)
		return self.fusion(fused)
