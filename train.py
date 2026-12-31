"""GPU-accelerated shared-frontend training for DigitSense v5.0."""

import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from dataset import CLASS_NAMES
from frontend import (
    AMBIENT_SNR_DB,
    FREQ_MASK_PARAM,
    N_FREQ_MASKS,
    N_TIME_MASKS,
    NOISE_MIX_PROBABILITY,
    NOISE_SPEECH_SOURCE_PROBABILITY,
    PITCH_SHIFT_PROBABILITY,
    PITCH_SHIFT_SEMITONES,
    SPEECH_SNR_DB,
    TIME_MASK_PARAM,
    TIME_SHIFT_PROBABILITY,
    TIME_SHIFT_RATIO,
    AudioToThreeChannelMel,
)
from model import (
    NUM_CLASSES,
    SpokenDigitCNN,
)

SEED = 42
VERSION_NAME = "v5.0"
EPOCHS = 30
LR = 0.001
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
CHECKPOINT_DIR = "models"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _autocast(device):
    return torch.autocast(device_type=device.type, enabled=device.type == "cuda")


def train_one_epoch(
    model, frontend, dataloader, criterion, optimizer, scaler, device
):
    model.train()
    frontend.train()
    running_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0

    for waveforms, targets in tqdm(dataloader, leave=False):
        waveforms = waveforms.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.no_grad():
            features = frontend(waveforms, targets)

        optimizer.zero_grad(set_to_none=True)
        with _autocast(device):
            outputs = model(features)
            loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.detach() * targets.size(0)
        correct += outputs.detach().argmax(dim=1).eq(targets).sum()
        total += targets.size(0)

    return (running_loss / total).item(), (correct * 100.0 / total).item()


def validate(model, frontend, dataloader, criterion, device):
    model.eval()
    frontend.eval()
    running_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0

    with torch.inference_mode():
        for waveforms, targets in dataloader:
            waveforms = waveforms.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            features = frontend(waveforms)
            with _autocast(device):
                outputs = model(features)
                loss = criterion(outputs, targets)
            running_loss += loss * targets.size(0)
            correct += outputs.argmax(dim=1).eq(targets).sum()
            total += targets.size(0)

    return (running_loss / total).item(), (correct * 100.0 / total).item()


def save_training_history(version_name, train_accs, val_accs, train_losses, val_losses, config):
    history = {
        "train_acc": train_accs,
        "val_acc": val_accs,
        "train_loss": train_losses,
        "val_loss": val_losses,
        "config": config,
    }
    with open(f"history_{version_name}.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    epochs = range(1, len(train_accs) + 1)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_accs, label="Train accuracy")
    plt.plot(epochs, val_accs, label="Validation accuracy")
    plt.title(f"Accuracy - {version_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_losses, label="Train loss")
    plt.plot(epochs, val_losses, label="Validation loss")
    plt.title(f"Loss - {version_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    curve_path = f"curve_{version_name}.png"
    plt.savefig(curve_path, dpi=300)
    plt.close()
    print(f"Training history saved to history_{version_name}.json and {curve_path}.")


def run_training(
    train_loader,
    val_loader,
    test_loader,
    version_name=VERSION_NAME,
    epochs=EPOCHS,
    lr=LR,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training DigitSense {version_name} on {device}.")
    set_seed()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    noise_bank = getattr(train_loader.dataset, "noise_bank", None)
    if (
        not noise_bank
        or noise_bank.get("ambient") is None
        or noise_bank.get("speech") is None
    ):
        raise ValueError(
            "The training dataset must provide train-split ambient and speech "
            "noise pools. Build it with dataset.create_dataloaders()."
        )
    frontend = AudioToThreeChannelMel(noise_bank=noise_bank).to(device)
    model = SpokenDigitCNN(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    model_filename = os.path.join(CHECKPOINT_DIR, f"digitsense_{version_name}.pth")
    train_accs, val_accs, train_losses, val_losses = [], [], [], []
    best_val_acc = -1.0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, frontend, train_loader, criterion, optimizer, scaler, device
        )
        val_loss, val_acc = validate(
            model, frontend, val_loader, criterion, device
        )
        scheduler.step()

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        print(
            f"Epoch {epoch}/{epochs} | LR {scheduler.get_last_lr()[0]:.6g} | "
            f"Train loss {train_loss:.4f}, accuracy {train_acc:.2f}% | "
            f"Validation loss {val_loss:.4f}, accuracy {val_acc:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_filename)
            print(f"Saved best checkpoint to {model_filename}.")

    save_training_history(
        version_name,
        train_accs,
        val_accs,
        train_losses,
        val_losses,
        {
            "version": version_name,
            "architecture": "CommandSense-inspired residual CNN",
            "frontend": "CommandSense torchaudio Log-Mel + delta + delta-delta",
            "seed": SEED,
            "epochs": epochs,
            "learning_rate": lr,
            "weight_decay": WEIGHT_DECAY,
            "label_smoothing": LABEL_SMOOTHING,
            "batch_size": getattr(train_loader, "batch_size", None),
            "best_validation_accuracy": round(best_val_acc, 2),
            "class_names": CLASS_NAMES,
            "num_classes": NUM_CLASSES,
            "time_shift_probability": TIME_SHIFT_PROBABILITY,
            "time_shift_max_ratio": TIME_SHIFT_RATIO,
            "pitch_shift_probability": PITCH_SHIFT_PROBABILITY,
            "pitch_shift_semitones": list(PITCH_SHIFT_SEMITONES),
            "real_noise_probability": NOISE_MIX_PROBABILITY,
            "ambient_snr_db": list(AMBIENT_SNR_DB),
            "speech_snr_db": list(SPEECH_SNR_DB),
            "speech_noise_source_probability": NOISE_SPEECH_SOURCE_PROBABILITY,
            "specaugment_frequency_masks": N_FREQ_MASKS,
            "specaugment_frequency_mask_param": FREQ_MASK_PARAM,
            "specaugment_time_masks": N_TIME_MASKS,
            "specaugment_time_mask_param": TIME_MASK_PARAM,
            "noise_pool_source": "train split only (CHiME-3 silence, LibriSpeech unknown)",
        },
    )

    model.load_state_dict(torch.load(model_filename, map_location=device))
    test_loss, test_acc = validate(
        model, frontend, test_loader, criterion, device
    )
    print(f"Test accuracy: {test_acc:.2f}% (loss {test_loss:.4f}).")


if __name__ == "__main__":
    from dataset import create_dataloaders

    train_loader, val_loader, test_loader = create_dataloaders()
    run_training(train_loader, val_loader, test_loader)
