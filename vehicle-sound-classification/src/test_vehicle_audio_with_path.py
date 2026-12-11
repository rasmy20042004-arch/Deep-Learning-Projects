from pathlib import Path
import sys
import warnings

import numpy as np
import librosa
import soundfile as sf
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import mobilenet_v2
from PIL import Image
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "runs" / "TrainingOutput" / "vehicle_mobilenetv2_best.pth"
TEST_OUTPUT_DIR = PROJECT_DIR / "runs" / "TestOutput"

# ============================================================
# PUT YOUR TEST AUDIO PATH HERE
# ============================================================
# Example:

AUDIO_FILE = None

# Used only if the checkpoint does not contain preprocessing metadata.
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CLIP_SECONDS = 5.0
DEFAULT_N_MELS = 128
DEFAULT_N_FFT = 1024
DEFAULT_HOP_LENGTH = 512
DEFAULT_FMIN = 20
DEFAULT_FMAX = 8000
DEFAULT_TOP_DB = 80
DEFAULT_IMAGE_SIZE = 224

MIN_AUDIO_SECONDS = 1.0
CHUNK_OVERLAP = 0.50
MAX_CHUNKS_PER_FILE = 5

AUDIO_TYPES = [
    ("Audio files", "*.wav *.mp3 *.flac *.ogg *.m4a *.aac"),
    ("WAV files", "*.wav"),
    ("MP3 files", "*.mp3"),
    ("All files", "*.*"),
]

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# FILE PICKER
# ============================================================
def choose_audio_file() -> Path | None:
    """Open a Windows file picker. Falls back to typed path if Tkinter fails."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Choose a vehicle audio file",
            initialdir=str(PROJECT_DIR),
            filetypes=AUDIO_TYPES,
        )
        root.destroy()

        if not selected:
            return None
        return Path(selected)
    except Exception as exc:
        print(f"File picker unavailable: {exc}")
        typed = input("Paste the full audio file path: ").strip().strip('"')
        return Path(typed) if typed else None


# ============================================================
# LOAD MODEL + TRAINING METADATA
# ============================================================
def load_checkpoint_and_model(device: torch.device):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}\n\n"
            "Run the training script first or update MODEL_PATH."
        )

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    display_map = checkpoint.get("display_name_map", {})
    prep = checkpoint.get("preprocessing", {})

    config = {
        "sample_rate": int(prep.get("sample_rate", DEFAULT_SAMPLE_RATE)),
        "clip_seconds": float(prep.get("clip_seconds", DEFAULT_CLIP_SECONDS)),
        "n_mels": int(prep.get("n_mels", DEFAULT_N_MELS)),
        "n_fft": int(prep.get("n_fft", DEFAULT_N_FFT)),
        "hop_length": int(prep.get("hop_length", DEFAULT_HOP_LENGTH)),
        "fmin": int(prep.get("fmin", DEFAULT_FMIN)),
        "fmax": int(prep.get("fmax", DEFAULT_FMAX)),
        "top_db": int(prep.get("top_db", DEFAULT_TOP_DB)),
        "image_size": int(prep.get("image_size", DEFAULT_IMAGE_SIZE)),
    }

    model = mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.30),
        nn.Linear(in_features, len(class_names)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model, class_names, display_map, config, checkpoint


def pretty_name(raw_name: str, display_map: dict) -> str:
    return str(display_map.get(raw_name, raw_name))


# ============================================================
# AUDIO PREPROCESSING
# ============================================================
def load_and_clean_audio(audio_path: Path, sample_rate: int) -> np.ndarray:
    """Decode audio, convert to mono, resample, remove DC, and peak-normalize."""
    first_error = None

    try:
        y, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    except Exception as exc:
        first_error = exc
        try:
            y, original_sr = sf.read(
                str(audio_path),
                dtype="float32",
                always_2d=False,
            )
            y = np.asarray(y, dtype=np.float32)

            if y.ndim == 2:
                y = np.mean(y, axis=1)
            elif y.ndim > 2:
                raise ValueError(f"Unsupported audio shape: {y.shape}")

            if int(original_sr) != sample_rate:
                y = librosa.resample(
                    y,
                    orig_sr=int(original_sr),
                    target_sr=sample_rate,
                )
        except Exception as fallback_exc:
            raise RuntimeError(
                "Could not decode audio. "
                f"librosa: {type(first_error).__name__}: {first_error}; "
                f"soundfile: {type(fallback_exc).__name__}: {fallback_exc}"
            ) from fallback_exc

    y = np.asarray(y, dtype=np.float32).reshape(-1)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    if y.size == 0:
        raise ValueError("Audio contains no samples.")

    y = y - float(np.mean(y))

    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y / peak

    return y.astype(np.float32)


def split_audio_into_chunks(y: np.ndarray, sample_rate: int, clip_seconds: float):
    clip_samples = int(sample_rate * clip_seconds)
    min_samples = int(sample_rate * MIN_AUDIO_SECONDS)

    if len(y) < min_samples:
        return []

    if len(y) <= clip_samples:
        padded = np.zeros(clip_samples, dtype=np.float32)
        padded[: len(y)] = y
        return [padded]

    step = max(1, int(clip_samples * (1.0 - CHUNK_OVERLAP)))
    starts = list(range(0, len(y) - clip_samples + 1, step))

    final_start = len(y) - clip_samples
    if starts and final_start - starts[-1] > step // 3:
        starts.append(final_start)

    if len(starts) > MAX_CHUNKS_PER_FILE:
        idx = np.linspace(0, len(starts) - 1, MAX_CHUNKS_PER_FILE).round().astype(int)
        starts = [starts[i] for i in idx]

    return [y[s:s + clip_samples].astype(np.float32) for s in starts]


def audio_to_logmel(chunk: np.ndarray, cfg: dict) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=chunk,
        sr=cfg["sample_rate"],
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"],
        fmin=cfg["fmin"],
        fmax=cfg["fmax"],
        power=2.0,
    )

    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=cfg["top_db"])
    mel_min = float(mel_db.min())
    mel_max = float(mel_db.max())
    mel_norm = (mel_db - mel_min) / (mel_max - mel_min + 1e-8)
    return mel_norm.astype(np.float32)


# ============================================================
# MODEL INPUT
# ============================================================
def make_eval_transform(image_size: int):
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])


def mel_to_tensor(mel_norm: np.ndarray, eval_tf) -> torch.Tensor:
    image_u8 = np.clip(mel_norm * 255.0, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(image_u8, mode="L")
    return eval_tf(pil_img)


def save_mel_image(mel_norm: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image_u8 = np.clip(mel_norm * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(image_u8, mode="L").save(path)


# ============================================================
# PREDICTION
# ============================================================
def predict_audio(audio_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print("RANDOM VEHICLE AUDIO TEST")
    print("=" * 72)
    print(f"Device : {device}")
    if device.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")

    model, class_names, display_map, cfg, checkpoint = load_checkpoint_and_model(device)

    print(f"Model  : {MODEL_PATH}")
    print(f"Audio  : {audio_path}")
    print(
        "Config : "
        f"{cfg['sample_rate']} Hz | {cfg['clip_seconds']:.1f}s | "
        f"Mel={cfg['n_mels']} | FFT={cfg['n_fft']} | Hop={cfg['hop_length']}"
    )

    y = load_and_clean_audio(audio_path, cfg["sample_rate"])
    duration = len(y) / cfg["sample_rate"]
    print(f"Duration: {duration:.2f} seconds")

    chunks = split_audio_into_chunks(y, cfg["sample_rate"], cfg["clip_seconds"])
    if not chunks:
        raise ValueError(
            f"Audio is shorter than {MIN_AUDIO_SECONDS:.1f} second. "
            "Choose a longer recording."
        )

    print(f"Chunks used: {len(chunks)}")

    eval_tf = make_eval_transform(cfg["image_size"])
    chunk_probs = []
    mel_images = []

    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in audio_path.stem)
    file_output_dir = TEST_OUTPUT_DIR / safe_stem
    file_output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i, chunk in enumerate(chunks, start=1):
            mel_norm = audio_to_logmel(chunk, cfg)
            mel_images.append(mel_norm)

            spectrogram_path = file_output_dir / f"spectrogram_chunk_{i:02d}.png"
            save_mel_image(mel_norm, spectrogram_path)

            x = mel_to_tensor(mel_norm, eval_tf).unsqueeze(0).to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            chunk_probs.append(probs)

            idx = int(np.argmax(probs))
            print(
                f"Chunk {i}: {pretty_name(class_names[idx], display_map)} "
                f"({probs[idx] * 100:.2f}%)"
            )

    mean_probs = np.mean(np.stack(chunk_probs, axis=0), axis=0)
    order = np.argsort(mean_probs)[::-1]
    top_idx = int(order[0])
    predicted_name = pretty_name(class_names[top_idx], display_map)
    confidence = float(mean_probs[top_idx] * 100.0)

    print("\n" + "=" * 72)
    print(f"FINAL PREDICTION : {predicted_name}")
    print(f"CONFIDENCE       : {confidence:.2f}%")
    print("=" * 72)

    print("\nTop probabilities:")
    for idx in order:
        name = pretty_name(class_names[int(idx)], display_map)
        print(f"  {name:15s}: {mean_probs[int(idx)] * 100:6.2f}%")

    best_epoch = checkpoint.get("epoch")
    best_f1 = checkpoint.get("best_val_macro_f1")
    if best_epoch is not None and best_f1 is not None:
        print(f"\nLoaded checkpoint: best epoch {best_epoch}, val macro-F1={float(best_f1):.4f}")

    # Save a simple text result.
    result_path = file_output_dir / "prediction.txt"
    with result_path.open("w", encoding="utf-8") as f:
        f.write(f"Audio: {audio_path}\n")
        f.write(f"Prediction: {predicted_name}\n")
        f.write(f"Confidence: {confidence:.2f}%\n\n")
        f.write("Class probabilities:\n")
        for idx in order:
            name = pretty_name(class_names[int(idx)], display_map)
            f.write(f"{name}: {mean_probs[int(idx)] * 100:.2f}%\n")

    print(f"\nSpectrogram(s) saved to: {file_output_dir}")
    print(f"Prediction report saved: {result_path}")

    # Display the first generated spectrogram. The final prediction is the
    # average across all chunks, so the title reflects the complete audio file.
    first_mel = mel_images[0]
    plt.figure(figsize=(10, 5))
    plt.imshow(first_mel, origin="lower", aspect="auto", cmap="magma")
    plt.title(f"Detected: {predicted_name} | Confidence: {confidence:.2f}%")
    plt.xlabel("Time frames")
    plt.ylabel("Mel-frequency bins")
    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN
# ============================================================
def main():
    # Priority 1: command-line path, if supplied.
    # Priority 2: AUDIO_FILE configured at the top of this script.
    if len(sys.argv) > 1:
        audio_path = Path(" ".join(sys.argv[1:]).strip('"'))
    else:
        audio_path = AUDIO_FILE if AUDIO_FILE is not None else choose_audio_file()

    if audio_path is None:
        print("AUDIO_FILE is not set.")
        return

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file does not exist: {audio_path}\n\n"
            "Change AUDIO_FILE near the top of this script to your real audio path."
        )

    predict_audio(audio_path)


if __name__ == "__main__":
    main()
