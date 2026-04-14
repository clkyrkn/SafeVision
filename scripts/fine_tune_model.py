import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from src.utils.config import load_config
from src.data.gtsrb_loader import get_gtsrb_dataloaders
from src.models.model_loader import get_model


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unfreeze_layer4_and_fc(model):
    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer4.parameters():
        param.requires_grad = True

    for param in model.fc.parameters():
        param.requires_grad = True

    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    all_preds = []
    all_labels = []

    for images, labels in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro")

    return epoch_loss, epoch_acc, epoch_f1


def evaluate(model, dataloader, criterion, device):
    model.eval()

    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validation", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro")

    return epoch_loss, epoch_acc, epoch_f1


def main():
    config = load_config("configs/baseline.yaml")
    set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_gtsrb_dataloaders(
        image_size=config["dataset"]["image_size"],
        batch_size=config["dataset"]["batch_size"],
        num_workers=config["dataset"]["num_workers"]
    )

    model = get_model(
        model_name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"]
    )

    fc_checkpoint = Path("outputs/training/best_resnet18_gtsrb_fc_only.pth")
    if not fc_checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {fc_checkpoint}")

    model.load_state_dict(torch.load(fc_checkpoint, map_location=device))
    model = unfreeze_layer4_and_fc(model)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam([
        {"params": model.layer4.parameters(), "lr": 1e-4},
        {"params": model.fc.parameters(), "lr": 5e-4},
    ])

    num_epochs = 5
    best_acc = 0.0

    output_dir = Path("outputs/fine_tuning")
    output_dir.mkdir(parents=True, exist_ok=True)

    history = []

    for epoch in range(num_epochs):
        print(f"\nEpoch [{epoch + 1}/{num_epochs}]")

        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc, val_f1 = evaluate(
            model, test_loader, criterion, device
        )

        epoch_log = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1
        }
        history.append(epoch_log)

        print(json.dumps(epoch_log, indent=4))

        if val_acc > best_acc:
            best_acc = val_acc
            checkpoint_path = output_dir / "best_resnet18_gtsrb_layer4_fc.pth"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved best model to {checkpoint_path}")

    history_path = output_dir / "fine_tuning_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)

    print("\nFine-tuning complete.")
    print(f"Best validation accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()