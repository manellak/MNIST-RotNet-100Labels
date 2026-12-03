"""Figure de vérification : une image MNIST et ses 3 rotations annotées."""

import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from rotations import rotate_batch

ANGLES = ["0°", "90°", "180°", "270°"]


def main():
    train = datasets.MNIST(root="../data", train=True, transform=transforms.ToTensor())
    # prendre un 7 (forme asymétrique, facile à vérifier visuellement)
    for i, (img, label) in enumerate(train):
        if label == 7:
            image = img.unsqueeze(0)  # [1, 1, 28, 28]
            break

    rotated, labels = rotate_batch(image)
    # rotated : [4, 1, 28, 28] — une image par rotation

    fig, axes = plt.subplots(1, 4, figsize=(10, 3))
    for k in range(4):
        axes[k].imshow(rotated[k, 0], cmap="gray")
        axes[k].set_title(f"classe {labels[k].item()} = {ANGLES[k]}")
        axes[k].axis("off")

    fig.suptitle(f"Vérification des rotations (chiffre {label})")
    plt.tight_layout()
    plt.savefig("../figures/rotation_verification.png", dpi=150)
    plt.close()
    print("Figure sauvegardée dans figures/rotation_verification.png")


if __name__ == "__main__":
    main()
