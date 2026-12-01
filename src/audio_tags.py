"""
Stage 4, run 2: describe background noise with a pretrained audio-event model.

AST (Audio Spectrogram Transformer; Gong et al., Interspeech 2021), fine-tuned on AudioSet:
about 2 million YouTube clips labelled with 527 sound classes such as "Speech",
"Hubbub, speech noise, speech babble", "Crowd", "Water", "Stream", "Wind". Unlike run 1's
hand-made features, it already knows what these sounds are, so it can recognise them in
environments that were never part of our training data.

For each clip it gives
  - the probability of each of the 527 AudioSet classes, and
  - a 768-number summary (embedding) of the sound.
"""
import numpy as np

AST = ("MIT/ast-finetuned-audioset-10-10-0.4593", "f826b80d28226b62986cc218e5cec390b1096902")

# AudioSet classes for the two kinds of sound that hurt voice in Stage 3
SOUND_GROUPS = {
    "babble": ["Speech", "Conversation", "Chatter", "Crowd", "Hubbub, speech noise, speech babble",
               "Narration, monologue", "Children shouting", "Babbling"],
    "water_wind": ["Water", "Stream", "Waterfall", "Ocean", "Waves, surf", "Rain", "Raindrop", "Gurgling",
                   "Splash, splatter", "Wind", "Wind noise (microphone)", "Rustling leaves"],
}


def group_scores(probs: np.ndarray, labels: list) -> dict:
    """Per clip, the probability that some sound of each group is present (1 - P(none of them))."""
    out = {}
    for name, classes in SOUND_GROUPS.items():
        idx = [labels.index(c) for c in classes if c in labels]
        p = np.clip(probs[:, idx], 0, 1 - 1e-6) if idx else np.zeros((len(probs), 1))
        out[name] = 1 - np.prod(1 - p, axis=1)
    return out


class AudioTagger:
    def __init__(self, device="cpu"):
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        repo, revision = AST
        self.device = device
        self.extractor = ASTFeatureExtractor.from_pretrained(repo, revision=revision)
        self.model = ASTForAudioClassification.from_pretrained(repo, revision=revision).eval().to(device)
        self.labels = [self.model.config.id2label[i] for i in range(len(self.model.config.id2label))]

    def __call__(self, wavs, batch_size=16):
        """List of 16 kHz mono waveforms -> (probabilities (n, 527), embeddings (n, 768))."""
        import torch
        probs, embs = [], []
        for start in range(0, len(wavs), batch_size):
            inputs = self.extractor(list(wavs[start:start + batch_size]), sampling_rate=16_000, return_tensors="pt")
            with torch.no_grad():
                pooled = self.model.audio_spectrogram_transformer(inputs["input_values"].to(self.device)).pooler_output
                logits = self.model.classifier(pooled)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            embs.append(pooled.cpu().numpy())
        return np.concatenate(probs), np.concatenate(embs)
