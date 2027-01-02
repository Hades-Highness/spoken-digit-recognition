"""CommandSense-compatible audio features and train-only augmentations."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
import torchaudio.transforms as AT

from model import (
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    SILENCE_CLASS_INDEX,
    TARGET_LENGTH,
)

INT16_NORMALIZER = 32768.0
FRONTEND_METADATA_KEY = "digitsense.frontend"
FRONTEND_METADATA_VALUE = "commandsense-logmel-delta-v1"
PITCH_SHIFT_PROBABILITY = 0.3
PITCH_SHIFT_SEMITONES = (-1, 1)
PITCH_SHIFT_REFERENCE_HZ = 1000.0
PITCH_SHIFT_N_FFT = 512
TIME_SHIFT_PROBABILITY = 0.5
TIME_SHIFT_RATIO = 0.10
NOISE_MIX_PROBABILITY = 0.5
NOISE_SPEECH_SOURCE_PROBABILITY = 0.5
AMBIENT_SNR_DB = (5.0, 15.0)
SPEECH_SNR_DB = (15.0, 25.0)
FREQ_MASK_PARAM = 8
TIME_MASK_PARAM = 10
N_FREQ_MASKS = 2
N_TIME_MASKS = 2


def quantize_audio_to_int16(waveform: torch.Tensor) -> torch.Tensor:
    """Match the int16 waveform grid used by the dataset and CommandSense ONNX."""
    return torch.round(waveform.clamp(-1.0, 1.0) * 32767.0).to(torch.int16)


def _noise_pool_tensor(pool: torch.Tensor | None, name: str) -> torch.Tensor | None:
    if pool is None:
        return None
    if pool.ndim == 3 and pool.shape[1] == 1:
        pool = pool.squeeze(1)
    if pool.ndim != 2:
        raise ValueError(
            f"The {name} noise pool must have shape [clips, samples], "
            f"received {tuple(pool.shape)}."
        )
    if pool.shape[0] == 0:
        return None
    if pool.dtype == torch.int16:
        pool = pool.to(torch.float32) / INT16_NORMALIZER
    else:
        pool = pool.to(torch.float32)
    return pool.contiguous()


class WaveformNoiseMixer(nn.Module):
    """Mix real ambient noise or speech at a sampled, controlled SNR."""

    def __init__(
        self,
        noise_bank: dict[str, torch.Tensor] | None,
        silence_index: int = SILENCE_CLASS_INDEX,
    ):
        super().__init__()
        noise_bank = noise_bank or {}
        self.register_buffer(
            "ambient_noise",
            _noise_pool_tensor(noise_bank.get("ambient"), "ambient"),
            persistent=False,
        )
        self.register_buffer(
            "speech_noise",
            _noise_pool_tensor(noise_bank.get("speech"), "speech"),
            persistent=False,
        )
        self.silence_index = silence_index

    @property
    def enabled(self) -> bool:
        return self.training and (
            self.ambient_noise is not None or self.speech_noise is not None
        )

    def forward(self, audio: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return audio

        eligible = targets.reshape(-1) != self.silence_index
        eligible &= (
            torch.rand(audio.shape[0], device=audio.device)
            < NOISE_MIX_PROBABILITY
        )
        rows = torch.nonzero(eligible, as_tuple=False).flatten()
        if rows.numel() == 0:
            return audio

        if self.ambient_noise is not None and self.speech_noise is not None:
            use_speech = (
                torch.rand(rows.numel(), device=audio.device)
                < NOISE_SPEECH_SOURCE_PROBABILITY
            )
            ambient_rows = rows[~use_speech]
            speech_rows = rows[use_speech]
        elif self.speech_noise is not None:
            ambient_rows = rows[:0]
            speech_rows = rows
        else:
            ambient_rows = rows
            speech_rows = rows[:0]

        mixed = audio.clone()
        if ambient_rows.numel():
            mixed[ambient_rows] = self._mix_rows(
                audio[ambient_rows], self.ambient_noise, AMBIENT_SNR_DB
            )
        if speech_rows.numel():
            mixed[speech_rows] = self._mix_rows(
                audio[speech_rows], self.speech_noise, SPEECH_SNR_DB
            )
        return mixed

    @staticmethod
    def _mix_rows(
        clean: torch.Tensor, pool: torch.Tensor, snr_range: tuple[float, float]
    ) -> torch.Tensor:
        indices = torch.randint(pool.shape[0], (clean.shape[0],), device=pool.device)
        noise = pool[indices].to(clean.device)
        if noise.shape[-1] > clean.shape[-1]:
            noise = noise[..., : clean.shape[-1]]
        elif noise.shape[-1] < clean.shape[-1]:
            noise = F.pad(noise, (0, clean.shape[-1] - noise.shape[-1]))

        clean_rms = clean.square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
        noise_rms = noise.square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
        low, high = snr_range
        snr = torch.empty((clean.shape[0], 1), device=clean.device).uniform_(low, high)
        gain = (clean_rms / noise_rms) * torch.pow(10.0, -snr / 20.0)
        mixed = clean + gain * noise
        peak = mixed.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(peak > 1.0, 1.0 / peak.clamp_min(1e-8), 1.0)
        return (mixed * scale).clamp(-1.0, 1.0)


class WaveformAugmentation(nn.Module):
    """Apply CommandSense-style time shift and lightweight spectral pitch shift."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "pitch_window",
            torch.hann_window(PITCH_SHIFT_N_FFT, periodic=True),
            persistent=False,
        )
        self.pitch_bin_shifts = tuple(
            self._semitone_to_bins(step) for step in PITCH_SHIFT_SEMITONES
        )

    @staticmethod
    def _semitone_to_bins(semitones: int) -> int:
        shift_hz = PITCH_SHIFT_REFERENCE_HZ * (2.0 ** (semitones / 12.0) - 1.0)
        bins = int(round(shift_hz / (SAMPLE_RATE / PITCH_SHIFT_N_FFT)))
        return bins or (1 if semitones > 0 else -1)

    def forward(self, audio: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
        if not self.training or not bool(eligible.any()):
            return audio
        return self._pitch_shift(self._time_shift(audio, eligible), eligible)

    @staticmethod
    def _time_shift(audio: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
        max_shift = int(round(audio.shape[-1] * TIME_SHIFT_RATIO))
        if (
            max_shift == 0
            or float(torch.rand((), device=audio.device))
            >= TIME_SHIFT_PROBABILITY
        ):
            return audio
        shift = int(
            torch.randint(-max_shift, max_shift + 1, (), device=audio.device)
        )
        if shift == 0:
            return audio
        if bool(eligible.all()):
            return torch.roll(audio, shifts=shift, dims=-1)
        shifted = audio.clone()
        shifted[eligible] = torch.roll(audio[eligible], shifts=shift, dims=-1)
        return shifted

    def _pitch_shift(
        self, audio: torch.Tensor, eligible: torch.Tensor
    ) -> torch.Tensor:
        chosen = torch.tensor(
            self.pitch_bin_shifts, dtype=torch.long, device=audio.device
        )
        choices = chosen[
            torch.randint(chosen.numel(), (audio.shape[0],), device=audio.device)
        ]
        choices = torch.where(
            (torch.rand(audio.shape[0], device=audio.device) < PITCH_SHIFT_PROBABILITY)
            & eligible,
            choices,
            torch.zeros_like(choices),
        )
        if not bool((choices != 0).any()):
            return audio

        shifted = audio.clone()
        for bins in self.pitch_bin_shifts:
            rows = torch.nonzero(choices == bins, as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            spectrum = torch.stft(
                audio[rows],
                n_fft=PITCH_SHIFT_N_FFT,
                hop_length=PITCH_SHIFT_N_FFT // 4,
                window=self.pitch_window.to(audio.dtype),
                center=True,
                return_complex=True,
            )
            spectrum = torch.roll(spectrum, shifts=bins, dims=-2)
            if bins > 0:
                spectrum[..., :bins, :] = 0
            else:
                spectrum[..., bins:, :] = 0
            shifted[rows] = torch.istft(
                spectrum,
                n_fft=PITCH_SHIFT_N_FFT,
                hop_length=PITCH_SHIFT_N_FFT // 4,
                window=self.pitch_window.to(audio.dtype),
                length=audio.shape[-1],
            )
        return shifted


class AudioToThreeChannelMel(nn.Module):
    """Raw int16 audio to CommandSense-compatible Log-Mel, delta, and delta-delta."""

    def __init__(
        self,
        noise_bank: dict[str, torch.Tensor] | None = None,
        augment: bool = True,
        silence_index: int = SILENCE_CLASS_INDEX,
    ):
        super().__init__()
        self.augment = augment
        self.silence_index = silence_index
        self.mel_spectrogram = AT.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            win_length=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
        )
        self.noise_mixer = WaveformNoiseMixer(noise_bank, silence_index)
        self.waveform_augmentation = WaveformAugmentation()
        self.freq_masking = nn.ModuleList(
            AT.FrequencyMasking(freq_mask_param=FREQ_MASK_PARAM, iid_masks=True)
            for _ in range(N_FREQ_MASKS)
        )
        self.time_masking = nn.ModuleList(
            AT.TimeMasking(time_mask_param=TIME_MASK_PARAM, iid_masks=True)
            for _ in range(N_TIME_MASKS)
        )

    def forward(
        self, audio: torch.Tensor, targets: torch.Tensor | None = None
    ) -> torch.Tensor:
        if audio.dtype != torch.float32:
            audio = audio.to(torch.float32)
        audio = audio / INT16_NORMALIZER
        if audio.ndim == 3 and audio.shape[1] == 1:
            audio = audio.squeeze(1)
        if audio.ndim != 2 or audio.shape[-1] != TARGET_LENGTH:
            raise ValueError(
                f"Expected audio shaped [batch, {TARGET_LENGTH}], received "
                f"{tuple(audio.shape)}."
            )

        eligible = None
        if targets is not None:
            eligible = targets.reshape(-1) != self.silence_index
        if self.augment and self.training and targets is not None:
            audio = self.noise_mixer(audio, targets)
            if eligible is not None:
                audio = self.waveform_augmentation(audio, eligible)

        log_mel = torch.log(self.mel_spectrogram(audio) + 1e-6)
        delta = AF.compute_deltas(log_mel)
        delta_delta = AF.compute_deltas(delta)
        features = torch.stack((log_mel, delta, delta_delta), dim=1)

        if self.augment and self.training and eligible is not None:
            original = features
            augmented = features
            for masking in self.freq_masking:
                augmented = masking(augmented)
            for masking in self.time_masking:
                augmented = masking(augmented)
            keep = eligible.reshape(-1, 1, 1, 1)
            features = torch.where(keep, augmented, original)

        return features


class RealValuedSpectrogram(nn.Module):
    """Replace complex STFT output with real-valued power operations for ONNX."""

    def __init__(self, source: AT.Spectrogram):
        super().__init__()
        self.n_fft = source.n_fft
        self.hop_length = source.hop_length
        self.win_length = source.win_length
        self.center = source.center
        self.pad_mode = source.pad_mode
        self.normalized = source.normalized
        self.onesided = source.onesided
        self.power = source.power
        self.register_buffer("window", source.window)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(waveform.dtype),
            center=self.center,
            pad_mode=self.pad_mode,
            normalized=self.normalized,
            onesided=self.onesided,
            return_complex=False,
        )
        power = stft.pow(2.0).sum(dim=-1)
        return power if self.power == 2.0 else power.pow(0.5)


class RawAudioDigitSenseFrontend(nn.Module):
    """ONNX-safe raw-audio frontend matching the training transform."""

    def __init__(self):
        super().__init__()
        self.mel_spectrogram = AT.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            win_length=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
        )
        self.mel_spectrogram.spectrogram = RealValuedSpectrogram(
            self.mel_spectrogram.spectrogram
        )
        self.register_buffer(
            "delta_kernel",
            torch.arange(-2, 3, dtype=torch.float32)
            .reshape(1, 1, 5)
            .repeat(N_MELS, 1, 1),
        )
        self.delta_denom = 10.0

    def _delta(self, features: torch.Tensor) -> torch.Tensor:
        padded = F.pad(features, (2, 2), mode="replicate")
        return F.conv1d(
            padded, self.delta_kernel, groups=self.delta_kernel.shape[0]
        ) / self.delta_denom

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        pcm = quantize_audio_to_int16(waveform).to(torch.float32) / INT16_NORMALIZER
        log_mel = torch.log(self.mel_spectrogram(pcm) + 1e-6)
        delta = self._delta(log_mel)
        return torch.stack((log_mel, delta, self._delta(delta)), dim=1)
