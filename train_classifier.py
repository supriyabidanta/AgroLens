"""Fine-tune ResNet18 on PlantVillage and report accuracy on held-out images.

Example: python train_classifier.py --data PlantVillage --out leaf_classifier.pt
"""
import argparse
import random
from pathlib import Path

import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    NORMALIZE,
])
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    NORMALIZE,
])


def predict(model, loader, device):
    model.eval()
    truth, predicted = [], []
    with torch.no_grad():
        for x, y in loader:
            predicted += model(x.to(device)).argmax(1).tolist()
            truth += y.tolist()
    return truth, predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="folder with one subfolder per class")
    parser.add_argument("--out", default="leaf_classifier.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-pretrained", action="store_true", help="start from random weights")
    args = parser.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Some copies of PlantVillage hold a second copy of the dataset inside the first one.
    # ImageFolder would read that as one more class and put test images in the training set.
    nested = [str(d) for d in Path(args.data).glob("*/*") if d.is_dir()]
    if nested:
        parser.error(f"class folders must only hold images, but found folders inside them: {nested[:3]}")

    train_data = datasets.ImageFolder(args.data, TRAIN_TRANSFORM)
    eval_data = datasets.ImageFolder(args.data, EVAL_TRANSFORM)
    labels = train_data.targets
    train, rest = train_test_split(range(len(labels)), test_size=0.3, stratify=labels, random_state=0)
    val, test = train_test_split(rest, test_size=0.5, stratify=[labels[i] for i in rest], random_state=0)
    train_loader = DataLoader(Subset(train_data, train), args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(Subset(eval_data, val), args.batch_size, num_workers=args.workers)
    test_loader = DataLoader(Subset(eval_data, test), args.batch_size, num_workers=args.workers)

    model = models.resnet18(weights=None if args.no_pretrained else models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(train_data.classes))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss_fn(model(x.to(device)), y.to(device)).backward()
            optimizer.step()
        truth, predicted = predict(model, val_loader, device)
        accuracy = sum(t == p for t, p in zip(truth, predicted)) / len(truth)
        print(f"epoch {epoch + 1}: validation accuracy {accuracy:.3f}")
        if accuracy > best:
            best = accuracy
            torch.save({"class_names": train_data.classes, "state_dict": model.state_dict()}, args.out)

    model.load_state_dict(torch.load(args.out, map_location=device, weights_only=True)["state_dict"])
    truth, predicted = predict(model, test_loader, device)
    print(classification_report(truth, predicted, labels=range(len(train_data.classes)),
                                target_names=train_data.classes, zero_division=0))


if __name__ == "__main__":
    main()
