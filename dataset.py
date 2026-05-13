import os
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset
from PIL import Image

class SERDataset(Dataset):
    def __init__(self, root_dir, file_list, labels, sr=22050, duration=3, n_mels=128):
        """
        Args:
            root_dir: dataset directory
            file_list: list of file paths
            labels: corresponding encoded labels
        """
        self.root_dir = root_dir
        self.file_list = file_list
        self.labels = labels
        self.sr = sr
        self.duration = duration
        self.samples = sr * duration
        self.n_mels = n_mels

    def __len__(self):
        return len(self.file_list)

    def preprocess_audio(self, file_path):
        # Load audio
        signal, sr = librosa.load(file_path, sr=self.sr)

        # Pad or trim
        if len(signal) > self.samples:
            signal = signal[:self.samples]
        else:
            pad_width = self.samples - len(signal)
            signal = np.pad(signal, (0, pad_width))

        # Mel Spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=signal,
            sr=self.sr,
            n_mels=self.n_mels
        )

        # Convert to dB
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Normalize (0–1)
        mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (
            mel_spec_db.max() - mel_spec_db.min() + 1e-6
        )

        # Resize to 128x128
        img = Image.fromarray(mel_spec_db)
        img = img.resize((128, 128))
        mel_spec_resized = np.array(img)

        # Add channel dimension
        mel_spec_resized = np.expand_dims(mel_spec_resized, axis=0)

        return torch.tensor(mel_spec_resized, dtype=torch.float32)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        label = self.labels[idx]

        spec = self.preprocess_audio(file_path)
        return spec, torch.tensor(label, dtype=torch.long)