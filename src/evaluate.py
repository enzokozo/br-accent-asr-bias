from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

from src.normalize_text import normalize

MIN_WORDS = 4  # mesma regra de transform_coraa e transform_common_voice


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


def _bootstrap_ci(errors: np.ndarray, n_ref: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(errors), size=(n_boot, len(errors)))
    wers = errors[idx].sum(axis=1) / n_ref[idx].sum(axis=1)
    return np.percentile(wers, 2.5), np.percentile(wers, 97.5)


def wer_by_group(
    scored: pd.DataFrame,
    group_col: str = "accent",
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    rows = []
    for group, g in scored.groupby(group_col):
        errors = g["errors"].to_numpy()
        n_ref = g["n_ref"].to_numpy()
        low, high = _bootstrap_ci(errors, n_ref, n_boot, seed)
        sem = g[~g["alucinacao"]]
        rows.append(
            {
                group_col: group,
                "n_audios": len(g),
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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(transcriptions_path)
    model_name = df["model"].iloc[0]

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
