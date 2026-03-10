from functools import lru_cache

import torch
import torch.nn as nn
from ptflops import get_model_complexity_info

try:
    from ..melbanks import LogMelFilterBanks
except ImportError:
    from melbanks import LogMelFilterBanks

from .config import AUDIO_LEN, GROUP_VALUES, LABEL_TO_IDX, MODEL_CHANNELS


def ensure_exact_groups(n_mels, groups):
    channel_sizes = (n_mels,) + MODEL_CHANNELS
    if any(size % groups != 0 for size in channel_sizes):
        raise ValueError(
            f"groups={groups} is invalid for n_mels={n_mels} and channels={MODEL_CHANNELS}. "
            "The experiment must use exact groups values."
        )


def supports_all_group_values(n_mels, groups_values=GROUP_VALUES):
    return all(
        (n_mels % groups == 0)
        and (MODEL_CHANNELS[0] % groups == 0)
        and (MODEL_CHANNELS[1] % groups == 0)
        for groups in groups_values
    )


def build_conv_encoder(n_mels, groups):
    ensure_exact_groups(n_mels, groups)
    hidden1, hidden2 = MODEL_CHANNELS
    return nn.Sequential(
        nn.Conv1d(n_mels, hidden1, kernel_size=5, padding=2, groups=groups),
        nn.BatchNorm1d(hidden1),
        nn.ReLU(),
        nn.MaxPool1d(4),
        nn.Conv1d(hidden1, hidden2, kernel_size=5, padding=2, groups=groups),
        nn.BatchNorm1d(hidden2),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
    )


class YesNoConvNet(nn.Module):
    def __init__(self, n_mels=80, groups=1):
        super().__init__()
        self.log_mel = LogMelFilterBanks(n_mels=n_mels)
        self.encoder = build_conv_encoder(n_mels, groups)
        self.classifier = nn.Linear(MODEL_CHANNELS[-1], len(LABEL_TO_IDX))

    def forward(self, waveforms):
        with torch.no_grad():
            features = self.log_mel(waveforms)
        encoded = self.encoder(features).squeeze(-1)
        return self.classifier(encoded)


class ConvClassifierForFlops(nn.Module):
    def __init__(self, n_mels=80, groups=1):
        super().__init__()
        self.encoder = build_conv_encoder(n_mels, groups)
        self.classifier = nn.Linear(MODEL_CHANNELS[-1], len(LABEL_TO_IDX))

    def forward(self, features):
        encoded = self.encoder(features).squeeze(-1)
        return self.classifier(encoded)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


@lru_cache(maxsize=None)
def infer_num_frames(n_mels):
    with torch.no_grad():
        dummy_waveform = torch.zeros(1, AUDIO_LEN)
        return int(LogMelFilterBanks(n_mels=n_mels)(dummy_waveform).shape[-1])


def compute_flops(n_mels, groups):
    model = ConvClassifierForFlops(n_mels=n_mels, groups=groups)
    num_frames = infer_num_frames(n_mels)
    macs, _ = get_model_complexity_info(
        model,
        (n_mels, num_frames),
        as_strings=False,
        print_per_layer_stat=False,
    )
    return int(macs * 2)
