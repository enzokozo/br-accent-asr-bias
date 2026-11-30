from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

from src.normalize_text import normalize

MIN_WORDS = 4  # mesma regra de transform_coraa e transform_common_voice
SPEAKER_COL = "client_id"


def score_utterances(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ref_norm"] = df["text"].apply(normalize)
    df["hyp_norm"] = df["hypothesis"].apply(normalize)

    counts = []
    for ref, hyp in zip(df["ref_norm"], df["hyp_norm"]):
        n_ref = len(ref.split())
        if not hyp:
            counts.append((n_ref, 0, n_ref, 0))
            continue
        out = jiwer.process_words(ref, hyp)
        counts.append((n_ref, out.substitutions, out.deletions, out.insertions))

    df[["n_ref", "substitutions", "deletions", "insertions"]] = counts
    df["errors"] = df["substitutions"] + df["deletions"] + df["insertions"]
    df["wer"] = df["errors"] / df["n_ref"]
    df["alucinacao"] = df["insertions"] > df["n_ref"]
    return df


def _has_speakers(df: pd.DataFrame) -> bool:
    return SPEAKER_COL in df.columns and df[SPEAKER_COL].notna().all()


def _bootstrap_ci(
    errors: np.ndarray,
    n_ref: np.ndarray,
    n_boot: int,
    seed: int,
    clusters: np.ndarray | None = None,
):
    if clusters is not None:
        # Reamostra falantes inteiros: áudios do mesmo falante não são independentes
        ids, inverse = np.unique(clusters, return_inverse=True)
        errors = np.bincount(inverse, weights=errors, minlength=len(ids))
        n_ref = np.bincount(inverse, weights=n_ref, minlength=len(ids))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(errors), size=(n_boot, len(errors)))
    wers = errors[idx].sum(axis=1) / n_ref[idx].sum(axis=1)
    return np.percentile(wers, 2.5), np.percentile(wers, 97.5)


def cap_per_speaker(
    scored: pd.DataFrame,
    max_per_speaker: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    if not _has_speakers(scored):
        raise ValueError(f"A coluna {SPEAKER_COL!r} é necessária para limitar áudios por falante")
    shuffled = scored.sample(frac=1, random_state=seed)
    capped = shuffled.groupby(SPEAKER_COL).head(max_per_speaker)
    return capped.sort_index().reset_index(drop=True)


def wer_by_group(
    scored: pd.DataFrame,
    group_col: str = "accent",
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    by_speaker = _has_speakers(scored)
    rows = []
    for group, g in scored.groupby(group_col):
        errors = g["errors"].to_numpy()
        n_ref = g["n_ref"].to_numpy()
        clusters = g[SPEAKER_COL].to_numpy() if by_speaker else None
        low, high = _bootstrap_ci(errors, n_ref, n_boot, seed, clusters)
        sem = g[~g["alucinacao"]]
        rows.append(
            {
                group_col: group,
                "n_audios": len(g),
                "n_falantes": g[SPEAKER_COL].nunique() if by_speaker else np.nan,
                "bootstrap": "falante" if by_speaker else "áudio",
                "n_palavras": int(n_ref.sum()),
                "wer": errors.sum() / n_ref.sum(),
                "ic95_inf": low,
                "ic95_sup": high,
                "n_alucinacoes": int(g["alucinacao"].sum()),
                "wer_sem_alucinacao": sem["errors"].sum() / sem["n_ref"].sum(),
                "substituicoes": int(g["substitutions"].sum()),
                "remocoes": int(g["deletions"].sum()),
                "insercoes": int(g["insertions"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("wer", ascending=False).reset_index(drop=True)


def filter_min_words(df: pd.DataFrame, min_words: int = MIN_WORDS) -> pd.DataFrame:
    n_words = df["text"].astype(str).str.split().str.len()
    return df[n_words >= min_words].reset_index(drop=True)


def evaluate_model(
    transcriptions_path: Path,
    dataset: str = "coraa",
    min_words: int = MIN_WORDS,
    speakers_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(transcriptions_path)
    model_name = df["model"].iloc[0]

    if speakers_path is not None and Path(speakers_path).exists() and SPEAKER_COL not in df.columns:
        speakers = pd.read_parquet(speakers_path)
        if SPEAKER_COL in speakers.columns:
            df = df.merge(speakers[["file_path", SPEAKER_COL]], on="file_path", how="left")

    kept = filter_min_words(df, min_words)
    if len(kept) < len(df):
        print(f"[{dataset} · {model_name}] {len(df) - len(kept)} áudios com menos de {min_words} palavras descartados")
    df = kept

    scored = score_utterances(df)
    scored.insert(0, "dataset", dataset)
    summary = wer_by_group(scored)
    summary.insert(0, "dataset", dataset)
    summary.insert(1, "model", model_name)

    return scored, summary
