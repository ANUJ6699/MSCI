import torch
from model import MultiModalCNN
from utils import CameraDataset, build_image_label_lists
from torch.utils.data import DataLoader
import os
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_recall_fscore_support  # pyright: ignore[reportMissingImports]
import numpy as np
import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]

# Load test dataset from the same folder structure used in training
root_dir = os.path.join("dataset")
image_list, label_list, class_names = build_image_label_lists(root_dir)

dataset = CameraDataset(image_list, label_list, target_size=224)
dataloader = DataLoader(dataset, batch_size=16, shuffle=False)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
checkpoint = torch.load("camera_model_cnn.pth", map_location=device, weights_only=False)
model = MultiModalCNN(num_classes=len(checkpoint.get("class_names", class_names))).to(device)
state_dict = checkpoint.get("model_state", checkpoint)
model.load_state_dict(state_dict)
model.eval()

preds, gts = [], []
with torch.no_grad():
	for prnu, edges, cfa, lens, labels in dataloader:
		prnu = prnu.to(device)
		edges = edges.to(device)
		cfa = cfa.to(device)
		lens = lens.to(device)
		outputs = model(prnu, edges, cfa, lens)
		preds.extend(outputs.argmax(1).cpu().numpy())
		gts.extend(labels.numpy())

acc = accuracy_score(gts, preds)
print("Accuracy:", acc)

# Per-class precision, recall, f1
prec, rec, f1, support = precision_recall_fscore_support(gts, preds, labels=list(range(len(class_names))), zero_division=0)
print("\nPer-class metrics:")
for i, cls in enumerate(class_names):
    print(f"{cls:30s}  support={int(support[i]):4d}  precision={prec[i]:.3f}  recall={rec[i]:.3f}  f1={f1[i]:.3f}")

print("\nMacro avg:  precision={:.3f}  recall={:.3f}  f1={:.3f}".format(np.mean(prec), np.mean(rec), np.mean(f1)))

# Confusion matrix (ordered by class_names)
cm = confusion_matrix(gts, preds, labels=list(range(len(class_names))))
print("\nConfusion Matrix (rows=true, cols=pred):\n", cm)

# Save confusion matrix heatmap
fig, ax = plt.subplots(figsize=(max(6, len(class_names)*0.8), max(5, len(class_names)*0.8)))
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)
ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
ax.set_ylabel('True label')
ax.set_xlabel('Predicted label')
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close(fig)

# Save per-class precision/recall/f1 bar chart
indices = np.arange(len(class_names))
width = 0.25
fig2, ax2 = plt.subplots(figsize=(max(8, len(class_names)*0.8), 5))
ax2.bar(indices - width, prec, width, label='Precision')
ax2.bar(indices, rec, width, label='Recall')
ax2.bar(indices + width, f1, width, label='F1')
ax2.set_xticks(indices)
ax2.set_xticklabels(class_names, rotation=45, ha='right')
ax2.set_ylabel('Score')
ax2.set_ylim(0, 1)
ax2.legend()
plt.tight_layout()
plt.savefig("per_class_metrics.png", dpi=150)
plt.close(fig2)


