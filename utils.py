import torch
import os
import glob
from typing import List, Tuple
from preprocess import extract_prnu, extract_edges, extract_cfa_residual, extract_lens_shading_map


def build_image_label_lists(root_dir: str, extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")) -> Tuple[List[str], List[int], List[str]]:
	# Classes are subdirectory names under root_dir
	class_names = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
	class_to_idx = {c: i for i, c in enumerate(class_names)}
	image_paths: List[str] = []
	labels: List[int] = []
	for cls in class_names:
		cls_dir = os.path.join(root_dir, cls)
		for ext in extensions:
			for p in glob.glob(os.path.join(cls_dir, f"*{ext}")):
				image_paths.append(p)
				labels.append(class_to_idx[cls])
	return image_paths, labels, class_names


class CameraDataset(torch.utils.data.Dataset):
	def __init__(self, image_list: List[str], label_list: List[int], target_size: int = 224):
		self.image_list = image_list
		self.label_list = label_list
		self.target_size = target_size

	def __len__(self) -> int:
		return len(self.image_list)

	def __getitem__(self, idx: int):
		img_path = self.image_list[idx]
		label = self.label_list[idx]
		prnu = extract_prnu(img_path, self.target_size).transpose(2, 0, 1)  # C,H,W
		edges = extract_edges(img_path, self.target_size).transpose(2, 0, 1)
		cfa = extract_cfa_residual(img_path, self.target_size).transpose(2, 0, 1)
		lens = extract_lens_shading_map(img_path, self.target_size).transpose(2, 0, 1)
		return (
			torch.tensor(prnu, dtype=torch.float32),
			torch.tensor(edges, dtype=torch.float32),
			torch.tensor(cfa, dtype=torch.float32),
			torch.tensor(lens, dtype=torch.float32),
			torch.tensor(label, dtype=torch.long),
		)
