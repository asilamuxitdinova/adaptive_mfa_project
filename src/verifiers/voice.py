"""
Voice (speaker) verifiers: are these two recordings from the same speaker?

Three verifiers are compared:
  - Baseline (no learning): mean and spread of each clip's log-mel spectrum, compared by cosine.
  - WeSpeaker ResNet34 (Wang et al., ICASSP 2023), pretrained on **VoxCeleb2 dev only**.
    VoxCeleb2's speakers do not overlap with VoxCeleb1's, and our test speakers come from
    VoxCeleb1, so this model has never heard them: a fair test. Main voice model.
  - SpeechBrain ECAPA-TDNN (Desplanques et al., Interspeech 2020), pretrained on VoxCeleb1 +
    VoxCeleb2. Our test speakers are among its training speakers, so its score is optimistic;
    it is included to show how much that inflates the result.

Neither model is trained here: evaluation only. Scores follow src.metrics: higher = same speaker.
"""
import numpy as np

SAMPLE_RATE = 16_000

WESPEAKER = ("Wespeaker/wespeaker-voxceleb-resnet34-LM", "f0c48c298fd835726c27956a5d617bad7115627e",
             "voxceleb_resnet34_LM.onnx")
ECAPA = ("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286")


def load_audio(path, sample_rate=SAMPLE_RATE) -> np.ndarray:
    """Mono float32 waveform in [-1, 1] at `sample_rate` (VoxCeleb is already 16 kHz)."""
    import soundfile as sf
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != sample_rate:
        import torch
        import torchaudio.functional as AF
        wav = AF.resample(torch.from_numpy(wav), sr, sample_rate).numpy()
    return wav


def fbank(wav: np.ndarray, sample_rate=SAMPLE_RATE, num_mel_bins=80):
    """Kaldi-style 80-dim log-mel filterbank, as WeSpeaker computes it, with mean removed per clip."""
    import torch
    import torchaudio.compliance.kaldi as kaldi
    x = torch.from_numpy(wav).float().unsqueeze(0) * (1 << 15)          # Kaldi expects 16-bit scale
    feats = kaldi.fbank(x, num_mel_bins=num_mel_bins, frame_length=25, frame_shift=10, dither=0.0,
                        sample_frequency=sample_rate, window_type="hamming", use_energy=False)
    return feats - feats.mean(dim=0)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-8)


def baseline_embedding(wav: np.ndarray) -> np.ndarray:
    """Per-clip mean and standard deviation of the (not mean-removed) log-mel spectrum."""
    import torch
    import torchaudio.compliance.kaldi as kaldi
    x = torch.from_numpy(wav).float().unsqueeze(0) * (1 << 15)
    feats = kaldi.fbank(x, num_mel_bins=40, dither=0.0, sample_frequency=SAMPLE_RATE).numpy()
    v = np.concatenate([feats.mean(axis=0), feats.std(axis=0)])
    return unit(v - v.mean())


class WeSpeakerEmbedder:
    """ResNet34 r-vector (256 numbers) via ONNX Runtime. `session` can be injected for tests."""
    name = "WeSpeaker ResNet34 (VoxCeleb2 only)"

    def __init__(self, device="cpu", session=None):
        if session is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            repo, revision, filename = WESPEAKER
            path = hf_hub_download(repo, filename, revision=revision)
            providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda"
                         else ["CPUExecutionProvider"])
            available = set(ort.get_available_providers())
            session = ort.InferenceSession(path, providers=[p for p in providers if p in available])
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        feats = fbank(wav).numpy()[None].astype(np.float32)              # (1, frames, 80)
        return unit(self.session.run(None, {self.input_name: feats})[0][0])


class EcapaEmbedder:
    """SpeechBrain ECAPA-TDNN (192 numbers)."""
    name = "ECAPA-TDNN (VoxCeleb1+2: test speakers seen in training)"

    def __init__(self, device="cpu"):
        from huggingface_hub import snapshot_download
        from speechbrain.inference.speaker import EncoderClassifier
        repo, revision = ECAPA
        local = snapshot_download(repo, revision=revision)
        self.device = "cuda:0" if device == "cuda" else device     # SpeechBrain wants an explicit GPU index
        self.model = EncoderClassifier.from_hparams(source=local, savedir=local, run_opts={"device": self.device})

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            emb = self.model.encode_batch(torch.from_numpy(wav).float().unsqueeze(0).to(self.device))
        return unit(emb.squeeze().cpu().numpy())


def cosine_scores(vectors: np.ndarray, rows_a, rows_b) -> np.ndarray:
    return (vectors[rows_a] * vectors[rows_b]).sum(axis=1)
