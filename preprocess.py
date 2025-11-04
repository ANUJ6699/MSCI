import cv2
import numpy as np


def _imread_resize(image_path: str, target_size: int) -> np.ndarray:
	image = cv2.imread(image_path, cv2.IMREAD_COLOR)
	if image is None:
		raise FileNotFoundError(f"Image not found: {image_path}")
	image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
	image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_AREA)
	return image


def extract_prnu(image_path: str, target_size: int = 224) -> np.ndarray:
	image = _imread_resize(image_path, target_size)
	# Convert back to BGR for OpenCV denoiser expectations
	bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
	denoised = cv2.fastNlMeansDenoisingColored(bgr, None, 10, 10, 7, 21)
	denoised_rgb = cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)
	prnu = cv2.subtract(image.astype(np.float32), denoised_rgb.astype(np.float32))
	prnu = (prnu - prnu.min()) / (prnu.max() - prnu.min() + 1e-6)
	return prnu.astype(np.float32)


def extract_edges(image_path: str, target_size: int = 224) -> np.ndarray:
	image = _imread_resize(image_path, target_size)
	gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
	edges = cv2.Canny(gray, 100, 200)
	edges = edges.astype(np.float32) / 255.0
	edges = np.expand_dims(edges, axis=2)
	return edges


def load_rgb(image_path: str, target_size: int = 224) -> np.ndarray:
	rgb = _imread_resize(image_path, target_size).astype(np.float32) / 255.0
	return rgb


def extract_cfa_residual(image_path: str, target_size: int = 224) -> np.ndarray:
	# Approximate CFA/demosaicing artifacts via mosaic -> demosaic -> residual
	rgb = _imread_resize(image_path, target_size).astype(np.float32) / 255.0
	# Create Bayer mosaic (RGGB): keep R on even-even, G on even-odd/odd-even, B on odd-odd
	h, w, _ = rgb.shape
	mosaic = np.zeros((h, w), dtype=np.float32)
	r = rgb[:, :, 0]
	g = rgb[:, :, 1]
	b = rgb[:, :, 2]
	rows = np.arange(h)[:, None]
	cols = np.arange(w)[None, :]
	even_row = (rows % 2) == 0
	odd_row = ~even_row
	even_col = (cols % 2) == 0
	odd_col = ~even_col
	# RGGB pattern
	mosaic[even_row & even_col] = r[even_row & even_col]
	mosaic[even_row & odd_col] = g[even_row & odd_col]
	mosaic[odd_row & even_col] = g[odd_row & even_col]
	mosaic[odd_row & odd_col] = b[odd_row & odd_col]
	# Simple bilinear demosaicing
	mosaic_u8 = np.clip(mosaic * 255.0, 0, 255).astype(np.uint8)
	rk = cv2.demosaicing(mosaic_u8, cv2.COLOR_BayerRG2RGB).astype(np.float32) / 255.0
	residual = np.abs(rk - rgb)
	residual_gray = cv2.cvtColor((residual * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
	return np.expand_dims(residual_gray, axis=2)


def extract_lens_shading_map(image_path: str, target_size: int = 224) -> np.ndarray:
	# Proxy for lens/vignetting: radial intensity profile from grayscale with smoothing
	rgb = _imread_resize(image_path, target_size)
	gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
	gray_blur = cv2.GaussianBlur(gray, (31, 31), 0)
	# Normalize per-image
	min_v, max_v = gray_blur.min(), gray_blur.max()
	shade = (gray_blur - min_v) / (max_v - min_v + 1e-6)
	return np.expand_dims(shade.astype(np.float32), axis=2)
