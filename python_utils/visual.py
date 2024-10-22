import matplotlib.pyplot as plt
import torch
import numpy as np


# Custom function to create a grid of images
def make_grid(images, nrow=8, padding=2):
    c, h, w = images[0].shape
    grid = np.zeros((c, h * ((len(images) + nrow - 1) // nrow) + padding * ((len(images) + nrow - 1) // nrow - 1),
                     w * nrow + padding * (nrow - 1)))
    for i, img in enumerate(images):
        row = i // nrow
        col = i % nrow
        grid[:, row * (h + padding):row * (h + padding) + h,
             col * (w + padding):col * (w + padding) + w] = img.numpy()
    return torch.tensor(grid)

# Visualization function
def show(img, labels):
    npimg = img.numpy()
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.imshow(np.transpose(npimg, (1, 2, 0)), interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for i, label in enumerate(labels):
        label_str = f'{label[3]:.6f}'
        ax.text((i % 8) * 256 + 32, (i // 8) * 256 + 32, f'{label_str}', color='red', ha='center', va='center', fontsize=12)
    plt.show()