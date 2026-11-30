import io
from pathlib import Path
import time
import zipfile

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import pipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw" / "coraa"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TARGET_SR = 16_000

MODELS = {
    "whisper-small": "openai/whisper-small",
    "whisper-large-v3-turbo": "openai/whisper-large-v3-turbo",
    "wav2vec2-pt": "jonatasgrosman/wav2vec2-large-xlsr-53-portuguese",
}

NO_REPEAT_NGRAM = 6
TOKENS_PER_SECOND = 10
BASE_NEW_TOKENS = 20
MAX_NEW_TOKENS_CAP = 440  # limite do Whisper: 448 tokens


def load_asr(model_name: str = "whisper-small"):
    if model_name not in MODELS:
        raise ValueError(f"Modelo inválido: {model_name!r}. Disponíveis: {list(MODELS)}")
    use_gpu = torch.cuda.is_available()
    device = 0 if use_gpu else -1
    model_id = MODELS[model_name]
    is_whisper = "whisper" in model_id
    dtype = torch.float16 if (use_gpu and is_whisper) else torch.float32
    asr = pipeline(
        "automatic-speech-recognition",
        model=model_id,
        device=device,
        torch_dtype=dtype,
    )
    return asr, is_whisper


def _whisper_kwargs(audio: np.ndarray) -> dict:
    seconds = len(audio) / TARGET_SR
    max_tokens = int(BASE_NEW_TOKENS + TOKENS_PER_SECOND * seconds)
    return {
        "generate_kwargs": {
            "language": "portuguese",
            "task": "transcribe",
            "no_repeat_ngram_size": NO_REPEAT_NGRAM,
            "max_new_tokens": min(max_tokens, MAX_NEW_TOKENS_CAP),
        }
    }


def _zip_index(zip_file: zipfile.ZipFile) -> dict[str, str]:
    index = {}
    for name in zip_file.namelist():
        if name.lower().endswith(".wav"):
            parts = Path(name).parts
            for i in range(len(parts)):
                index.setdefault("/".join(parts[i:]), name)
    return index


def read_audio(zip_file: zipfile.ZipFile, inner_path: str) -> np.ndarray:
    with zip_file.open(inner_path) as file:
        audio, sr = sf.read(io.BytesIO(file.read()), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    return audio


def read_audio_file(audio_path: Path) -> np.ndarray:
    audio, _ = librosa.load(audio_path, sr=TARGET_SR, mono=True)
    return audio.astype(np.float32)


def _save(done: pd.DataFrame, results: list[dict], destination: Path) -> pd.DataFrame:
    done = pd.concat([done, pd.DataFrame(results)], ignore_index=True)
    done.to_parquet(destination, index=False)
    return done


def transcribe_sample(
    sample: pd.DataFrame,
    model_name: str = "whisper-small",
    split: str = "test",
    save_every: int = 20,
    dataset: str = "coraa",
    clips_dir: Path | None = None,
) -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    destination = PROCESSED_DIR / f"transcricoes_{dataset}_{model_name}.parquet"

    sample_paths = set(sample["file_path"])
    done = pd.read_parquet(destination) if destination.exists() else pd.DataFrame()
    done_paths = set(done["file_path"]) if not done.empty else set()
    pending = sample[~sample["file_path"].isin(done_paths)]
    print(f"[{model_name}] {len(sample_paths & done_paths)}/{len(sample)} já transcritos, {len(pending)} pendentes.")
    if pending.empty:
        return done[done["file_path"].isin(sample_paths)].reset_index(drop=True)

    asr, is_whisper = load_asr(model_name)
    results = []

    def _run_loop(audio_loader):
        nonlocal done, results
        for i, row in enumerate(pending.itertuples(index=False), start=1):
            audio = audio_loader(row.file_path)
            if audio is None:
                print(f"Áudio não encontrado: {row.file_path}")
                continue

            start = time.perf_counter()
            kwargs = _whisper_kwargs(audio) if is_whisper else {}
            output = asr({"raw": audio, "sampling_rate": TARGET_SR}, **kwargs)
            elapsed = time.perf_counter() - start

            record = row._asdict()
            record.update(
                hypothesis=output["text"].strip(),
                model=model_name,
                seconds=round(elapsed, 2),
            )
            results.append(record)

            if len(results) == save_every:
                done = _save(done, results, destination)
                results = []
                print(f"[{model_name}] {i}/{len(pending)} transcritos (salvo em {destination.name})")

    if clips_dir is not None:
        def _load_clip(file_path: str):
            path = clips_dir / Path(file_path).name
            return read_audio_file(path) if path.exists() else None
        _run_loop(_load_clip)
    else:
        zip_path = RAW_DIR / f"{split}.zip"
        with zipfile.ZipFile(zip_path) as zip_file:
            index = _zip_index(zip_file)
            def _load_zip(file_path: str):
                inner = index.get(file_path)
                return read_audio(zip_file, inner) if inner else None
            _run_loop(_load_zip)

    if results:
        done = _save(done, results, destination)
        print(f"[{model_name}] concluído ({len(done)} transcrições em {destination.name})")

    return done[done["file_path"].isin(sample_paths)].reset_index(drop=True)
