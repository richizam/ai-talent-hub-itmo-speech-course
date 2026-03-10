import copy
import json
import time
from pathlib import Path

import matplotlib
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio

from .config import (
    AUDIO_LEN,
    BATCH_SIZE,
    DEVICE,
    EPOCHS,
    GROUP_VALUES,
    LR,
    MODEL_CHANNELS,
    N_MELS_VALUES,
    PLOTS_DIR,
    RESULTS_PATH,
    SAMPLE_RATE,
    SEED,
    TARGET_LABELS,
)
from .data import YesNoSpeechCommands, make_loaders
from .models import YesNoConvNet, compute_flops, count_parameters, supports_all_group_values
from .utils import enable_fast_runtime, seed_everything

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    total_examples = 0

    for waveforms, labels in loader:
        waveforms = waveforms.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(waveforms)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / total_examples


def evaluate_accuracy(model, loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for waveforms, labels in loader:
            waveforms = waveforms.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            logits = model(waveforms)
            predictions = logits.argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            total += labels.size(0)

    return correct / total if total else 0.0


def run_experiment(train_dataset, val_dataset, test_dataset, n_mels, groups):
    seed_everything(SEED)
    train_loader, val_loader, test_loader = make_loaders(train_dataset, val_dataset, test_dataset, SEED)

    print("\n" + "=" * 72)
    print(f"Training configuration: n_mels={n_mels}, groups={groups}")
    print("=" * 72)

    model = YesNoConvNet(n_mels=n_mels, groups=groups).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    train_losses = []
    val_accuracies = []
    epoch_times = []
    best_val_accuracy = -1.0
    best_epoch = 0
    best_state_dict = copy.deepcopy(model.state_dict())

    num_params = count_parameters(model)
    flops = compute_flops(n_mels, groups)
    print(f"Parameters: {num_params:,}")
    print(f"FLOPs: {flops:,}")

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        epoch_time = time.time() - epoch_start
        val_accuracy = evaluate_accuracy(model, val_loader)

        train_losses.append(train_loss)
        val_accuracies.append(val_accuracy)
        epoch_times.append(epoch_time)

        if val_accuracy >= best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"loss={train_loss:.4f} | val_acc={val_accuracy:.4f} | time={epoch_time:.2f}s"
        )

    model.load_state_dict(best_state_dict)
    test_accuracy = evaluate_accuracy(model, test_loader)
    print(f"Best epoch: {best_epoch} | best val acc: {best_val_accuracy:.4f}")
    print(f"Test accuracy (best checkpoint): {test_accuracy:.4f}")

    return {
        "n_mels": n_mels,
        "groups": groups,
        "num_params": num_params,
        "flops": flops,
        "train_losses": train_losses,
        "val_accuracies": val_accuracies,
        "epoch_times": epoch_times,
        "best_val_accuracy": best_val_accuracy,
        "best_epoch": best_epoch,
        "test_accuracy": test_accuracy,
        "avg_epoch_time": sum(epoch_times) / len(epoch_times),
    }


def create_melbanks_comparison_plot(dataset):
    sample_path, _, label, speaker_id, utterance = dataset.sample_metadata(0)
    waveform, _ = dataset[0]
    waveform = waveform.unsqueeze(0)

    try:
        from ..melbanks import LogMelFilterBanks
    except ImportError:
        from melbanks import LogMelFilterBanks

    reference = torch.log(
        torchaudio.transforms.MelSpectrogram(hop_length=160, n_mels=80)(waveform) + 1e-6
    )
    custom = LogMelFilterBanks()(waveform)
    abs_difference = (reference - custom).abs()

    if reference.shape != custom.shape:
        raise AssertionError("LogMelFilterBanks shape does not match torchaudio MelSpectrogram")
    if not torch.allclose(reference, custom):
        raise AssertionError("LogMelFilterBanks values do not match torchaudio MelSpectrogram")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    figure_path = PLOTS_DIR / "melbanks_comparison.png"

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    panels = (
        (reference.squeeze(0).numpy(), "torchaudio log-Mel"),
        (custom.squeeze(0).numpy(), "Custom LogMelFilterBanks"),
        (abs_difference.squeeze(0).numpy(), "Absolute difference"),
    )

    for axis, (matrix, title) in zip(axes, panels):
        image = axis.imshow(matrix, origin="lower", aspect="auto")
        axis.set_title(title)
        axis.set_xlabel("Frame")
        axis.set_ylabel("Mel bin")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    base_dir = Path(__file__).resolve().parent.parent
    return {
        "sample_path": str(Path(sample_path).resolve().relative_to(base_dir.resolve())),
        "label": label,
        "speaker_id": speaker_id,
        "utterance": int(utterance),
        "max_abs_diff": float(abs_difference.max().item()),
    }


def plot_nmels_experiments(results):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, EPOCHS + 1))

    fig, ax = plt.subplots(figsize=(8, 5))
    for result in results:
        ax.plot(epochs, result["train_losses"], label=f"n_mels={result['n_mels']}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train loss")
    ax.set_title("Train loss for different n_mels")
    ax.grid(True)
    ax.legend()
    fig.savefig(PLOTS_DIR / "nmels_train_loss.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for result in results:
        ax.plot(epochs, result["val_accuracies"], label=f"n_mels={result['n_mels']}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Validation accuracy for different n_mels")
    ax.grid(True)
    ax.legend()
    fig.savefig(PLOTS_DIR / "nmels_val_acc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        [str(result["n_mels"]) for result in results],
        [result["test_accuracy"] for result in results],
        color=["#1f77b4", "#2ca02c", "#ff7f0e"],
    )
    ax.set_xlabel("n_mels")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Test accuracy vs n_mels")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y")
    fig.savefig(PLOTS_DIR / "nmels_test_acc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_groups_experiments(results):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    group_values = [result["groups"] for result in results]
    epochs = list(range(1, EPOCHS + 1))

    fig, ax = plt.subplots(figsize=(8, 5))
    for result in results:
        ax.plot(epochs, result["train_losses"], label=f"groups={result['groups']}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train loss")
    ax.set_title("Train loss for different groups")
    ax.grid(True)
    ax.legend()
    fig.savefig(PLOTS_DIR / "groups_train_loss.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(group_values, [result["avg_epoch_time"] for result in results], marker="o")
    ax.set_xlabel("Groups")
    ax.set_ylabel("Average epoch time (s)")
    ax.set_title("Epoch time vs groups")
    ax.grid(True)
    fig.savefig(PLOTS_DIR / "groups_epoch_time.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(group_values, [result["num_params"] for result in results], marker="o", color="#2ca02c")
    ax.set_xlabel("Groups")
    ax.set_ylabel("Parameters")
    ax.set_title("Parameters vs groups")
    ax.grid(True)
    fig.savefig(PLOTS_DIR / "groups_params.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(group_values, [result["flops"] for result in results], marker="o", color="#ff7f0e")
    ax.set_xlabel("Groups")
    ax.set_ylabel("FLOPs")
    ax.set_title("FLOPs vs groups")
    ax.grid(True)
    fig.savefig(PLOTS_DIR / "groups_flops.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(group_values, [result["test_accuracy"] for result in results], marker="o", color="#9467bd")
    ax.set_xlabel("Groups")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Test accuracy vs groups")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True)
    fig.savefig(PLOTS_DIR / "groups_test_acc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_results_payload(train_dataset, val_dataset, test_dataset):
    dataset_info = {
        "train_size": len(train_dataset),
        "validation_size": len(val_dataset),
        "test_size": len(test_dataset),
        "labels": list(TARGET_LABELS),
        "sample_rate": SAMPLE_RATE,
        "audio_length": AUDIO_LEN,
    }

    print("Creating melbanks comparison plot...")
    melbanks_validation = create_melbanks_comparison_plot(val_dataset)

    print("\n" + "=" * 72)
    print("Experiment 1: varying n_mels with groups=1")
    print("=" * 72)
    nmels_results = []
    for n_mels in N_MELS_VALUES:
        nmels_results.append(run_experiment(train_dataset, val_dataset, test_dataset, n_mels=n_mels, groups=1))
    plot_nmels_experiments(nmels_results)

    exact_groups_candidates = [
        result for result in nmels_results if supports_all_group_values(result["n_mels"], GROUP_VALUES)
    ]
    if not exact_groups_candidates:
        raise ValueError("No n_mels configuration supports the required groups values exactly.")

    groups_baseline = max(exact_groups_candidates, key=lambda result: result["best_val_accuracy"])
    baseline_n_mels = groups_baseline["n_mels"]

    print("\n" + "=" * 72)
    print(f"Experiment 2: varying groups with exact groups values, baseline n_mels={baseline_n_mels}")
    print("=" * 72)
    groups_results = []
    for groups in GROUP_VALUES:
        groups_results.append(
            run_experiment(train_dataset, val_dataset, test_dataset, n_mels=baseline_n_mels, groups=groups)
        )
    plot_groups_experiments(groups_results)

    return {
        "config": {
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LR,
            "seed": SEED,
            "n_mels_values": list(N_MELS_VALUES),
            "group_values": list(GROUP_VALUES),
            "model_channels": list(MODEL_CHANNELS),
            "device": str(DEVICE),
        },
        "dataset": dataset_info,
        "melbanks_validation": melbanks_validation,
        "nmels_experiments": nmels_results,
        "groups_baseline": {
            "n_mels": baseline_n_mels,
            "selection_rule": (
                "highest validation accuracy among n_mels values that support exact groups "
                f"{list(GROUP_VALUES)} in both Conv1d layers"
            ),
        },
        "groups_experiments": groups_results,
    }


def run_training_pipeline():
    seed_everything(SEED)
    enable_fast_runtime()

    print(f"Device: {DEVICE}")
    print(f"Dataset root: {Path(__file__).resolve().parent.parent / 'data'}")
    print("Loading official SPEECHCOMMANDS splits...")

    train_dataset = YesNoSpeechCommands("training")
    val_dataset = YesNoSpeechCommands("validation")
    test_dataset = YesNoSpeechCommands("testing")

    all_results = build_results_payload(train_dataset, val_dataset, test_dataset)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(all_results, handle, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {RESULTS_PATH}")
    print(f"Plots saved to {PLOTS_DIR}")
    return all_results
