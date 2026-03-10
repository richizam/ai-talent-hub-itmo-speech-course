from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as torch_f
from torch.utils.data import DataLoader, Dataset
from torchaudio.datasets import SPEECHCOMMANDS

from .config import AUDIO_LEN, BATCH_SIZE, DATA_ROOT, LABEL_TO_IDX, SAMPLE_RATE


def prepare_waveform(waveform):
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    num_samples = waveform.size(-1)
    if num_samples > AUDIO_LEN:
        waveform = waveform[..., :AUDIO_LEN]
    elif num_samples < AUDIO_LEN:
        waveform = torch_f.pad(waveform, (0, AUDIO_LEN - num_samples))

    return waveform.squeeze(0)


class SoundFileSpeechCommands(SPEECHCOMMANDS):
    """Keep the official dataset class and splits, but load audio via soundfile."""

    def __getitem__(self, index):
        filepath, sample_rate, label, speaker_id, utterance = self.get_metadata(index)
        filepath = Path(filepath)
        if not filepath.is_absolute():
            filepath = Path(self._archive) / filepath

        waveform_np, actual_sample_rate = sf.read(str(filepath), dtype="float32")
        waveform = torch.from_numpy(waveform_np)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.transpose(0, 1)

        if actual_sample_rate != sample_rate:
            raise ValueError(f"Expected sample rate {sample_rate}, got {actual_sample_rate} for {filepath}")

        return waveform, sample_rate, label, speaker_id, utterance


class YesNoSpeechCommands(Dataset):
    def __init__(self, subset):
        self.subset = subset
        self.dataset = SoundFileSpeechCommands(root=str(DATA_ROOT), download=True, subset=subset)
        self.indices = []

        for index in range(len(self.dataset)):
            _, sample_rate, label, _, _ = self.dataset.get_metadata(index)
            if label in LABEL_TO_IDX:
                if sample_rate != SAMPLE_RATE:
                    raise ValueError(f"Expected sample rate {SAMPLE_RATE}, got {sample_rate}")
                self.indices.append(index)

        print(f"  {subset}: {len(self.indices)} samples")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        waveform, sample_rate, label, _, _ = self.dataset[self.indices[index]]
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Expected sample rate {SAMPLE_RATE}, got {sample_rate}")
        return prepare_waveform(waveform), LABEL_TO_IDX[label]

    def sample_metadata(self, index=0):
        filepath, sample_rate, label, speaker_id, utterance = self.dataset.get_metadata(self.indices[index])
        filepath = Path(filepath)
        if not filepath.is_absolute():
            filepath = Path(self.dataset._archive) / filepath
        return str(filepath), sample_rate, label, speaker_id, utterance


def make_loaders(train_dataset, val_dataset, test_dataset, seed):
    generator = torch.Generator().manual_seed(seed)
    common_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": 0,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **common_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **common_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **common_kwargs)
    return train_loader, val_loader, test_loader
