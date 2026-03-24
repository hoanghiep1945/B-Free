from PIL import Image
import matplotlib.pyplot as plt
import torch

from train_simple import get_transforms  # dùng lại augmentation của bạn

# 👉 sửa đường dẫn ảnh ở đây
img_path = "Dataset-train/train/fake/001_dalle2.png"

# load ảnh
img = Image.open(img_path).convert("RGB")

# lấy transform
train_tf, _ = get_transforms()

# áp dụng augmentation
img_aug = train_tf(img)

# chuyển tensor -> numpy để hiển thị
img_aug_np = img_aug.permute(1, 2, 0).numpy()

# vì có normalize nên cần scale lại
img_aug_np = (img_aug_np - img_aug_np.min()) / (img_aug_np.max() - img_aug_np.min())

# hiển thị
plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.imshow(img)
plt.title("Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_aug_np)
plt.title("Augmented")
plt.axis("off")

plt.tight_layout()
plt.show()