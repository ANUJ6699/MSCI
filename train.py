import torch
from torch.utils.data import DataLoader, random_split
from model import MultiModalCNN
from utils import CameraDataset, build_image_label_lists
import os
import numpy as np
import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]

# Config
batch_size = 16
num_epochs = 40
target_size = 224
root_dir = os.path.join("dataset")

# Build dataset from subfolders
image_list, label_list, class_names = build_image_label_lists(root_dir)
num_classes = len(class_names)

dataset = CameraDataset(image_list, label_list, target_size=target_size)

# Optional: split train/val
val_ratio = 0.1
val_len = max(1, int(len(dataset) * val_ratio))
train_len = len(dataset) - val_len
train_ds, val_ds = random_split(dataset, [train_len, val_len])

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

# Model, loss, optimizer
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = MultiModalCNN(num_classes).to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Training loop
train_losses = []
val_losses = []
val_accs = []
for epoch in range(num_epochs):
	model.train()
	running_loss = 0.0
	for prnu, edges, cfa, lens, labels in train_loader:
		prnu = prnu.to(device)
		edges = edges.to(device)
		cfa = cfa.to(device)
		lens = lens.to(device)
		labels = labels.to(device)
		outputs = model(prnu, edges, cfa, lens)
		loss = criterion(outputs, labels)
		optimizer.zero_grad()
		loss.backward()
		optimizer.step()
		running_loss += loss.item()

	# Validation
	model.eval()
	val_loss = 0.0
	correct = 0
	total = 0
	with torch.no_grad():
		for prnu, edges, cfa, lens, labels in val_loader:
			prnu = prnu.to(device)
			edges = edges.to(device)
			cfa = cfa.to(device)
			lens = lens.to(device)
			labels = labels.to(device)
			outputs = model(prnu, edges, cfa, lens)
			loss = criterion(outputs, labels)
			val_loss += loss.item()
			_, predicted = torch.max(outputs, 1)
			total += labels.size(0)
			correct += (predicted == labels).sum().item()

	train_loss_epoch = running_loss/len(train_loader)
	val_loss_epoch = val_loss/max(1,len(val_loader))
	val_acc_epoch = correct/max(1,total)
	train_losses.append(train_loss_epoch)
	val_losses.append(val_loss_epoch)
	val_accs.append(val_acc_epoch)

	print(f"Epoch {epoch+1}/{num_epochs} - train_loss: {train_loss_epoch:.4f} val_loss: {val_loss_epoch:.4f} val_acc: {val_acc_epoch:.4f}")

torch.save({
	"model_state": model.state_dict(),
	"class_names": class_names,
}, "camera_model_cnn.pth")

# Save training curves
epochs = np.arange(1, num_epochs+1)
fig, ax1 = plt.subplots(figsize=(8,5))
ax1.plot(epochs, train_losses, label='Train Loss')
ax1.plot(epochs, val_losses, label='Val Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend(loc='upper right')

ax2 = ax1.twinx()
ax2.plot(epochs, val_accs, color='green', label='Val Acc')
ax2.set_ylabel('Accuracy')
fig.legend(loc='lower right')
fig.tight_layout()
fig.savefig('training_curves.png', dpi=150)
plt.close(fig)
