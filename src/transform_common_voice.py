from datetime import datetime
import json
from pathlib import Path
import shutil
import tarfile

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw" / "common_voice"
CLIPS_DIR = RAW_DIR / "clips"
INTERIM_DIR = ROOT_DIR / "data" / "interim" / "common_voice"
MAPPING_PATH = ROOT_DIR / "data" / "reference" / "sotaques_mapeamento.csv"

MIN_WORDS = 4
RANDOM_STATE = 42


def find_tar_file() -> Path:
    candidates = sorted(RAW_DIR.glob("*.tar.gz")) + sorted(ROOT_DIR.glob("*.tar.gz"))
    if not candidates:
        raise FileNotFoundError(
            f"Nenhum .tar.gz do Common Voice encontrado em {RAW_DIR} ou na raiz do projeto."
        )
    return candidates[0]


def ensure_validated_tsv(tar_path: Path | None = None) -> Path:
    target = RAW_DIR / "validated.tsv"
    if target.exists():
        return target

    legacy = ROOT_DIR / "data" / "validated.tsv"
    if legacy.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(legacy, target)
        return target

    tar_path = tar_path or find_tar_file()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            if member.isfile() and Path(member.name).name == "validated.tsv":
                with tar.extractfile(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                return target
    raise FileNotFoundError(f"validated.tsv não encontrado em {tar_path}")


def load_accent_mapping() -> dict[str, str]:
    df_map = pd.read_csv(MAPPING_PATH)
    df_map = df_map.dropna(subset=["regiao"])
    df_map = df_map[df_map["regiao"].astype(str).str.strip() != ""]
    return dict(zip(df_map["sotaque"], df_map["regiao"].str.strip()))


def clean_common_voice(df: pd.DataFrame) -> pd.DataFrame:
    mapping = load_accent_mapping()
    df_clean = df[["client_id", "path", "accents", "sentence"]].copy()
    df_clean = df_clean.dropna(subset=["path", "accents", "sentence"])

    df_clean["accent"] = df_clean["accents"].map(mapping)
    df_clean = df_clean.dropna(subset=["accent"])

    df_clean["file_path"] = df_clean["path"].astype(str).str.strip()
    df_clean["text"] = df_clean["sentence"].astype(str).str.strip()
    df_clean = df_clean[df_clean["text"].apply(lambda t: len(t.split()) >= MIN_WORDS)]

    return df_clean[["file_path", "accent", "text", "client_id"]].reset_index(drop=True)


def transform_common_voice(tar_path: Path | None = None) -> Path:
    validated_path = ensure_validated_tsv(tar_path)
    df_raw = pd.read_csv(validated_path, sep="\t", low_memory=False)
    df_clean = clean_common_voice(df_raw)

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    destination = INTERIM_DIR / "cv_prepared.parquet"
    df_clean.to_parquet(destination, index=False)

    _register_provenance(
        {
            "source_file": validated_path.name,
            "target_file": destination.name,
            "rows_before": len(df_raw),
            "rows_after": len(df_clean),
            "accents": df_clean["accent"].value_counts().to_dict(),
            "decisions": [
                "Mapeamento explícito dos sotaques para as 5 regiões do Brasil (sotaques_mapeamento.csv)",
                f"Filtragem de frases com pelo menos {MIN_WORDS} palavras",
                "Padronização de colunas: file_path, accent, text, client_id",
            ],
            "transformed_at": datetime.now().isoformat(),
        }
    )
    return destination


def stratified_sample_cv(
    n_per_accent: int = 100,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    source = INTERIM_DIR / "cv_prepared.parquet"
    df = pd.read_parquet(source)

    menor_grupo = df["accent"].value_counts().min()
    if n_per_accent > menor_grupo:
        raise ValueError(
            f"n_per_accent={n_per_accent} é maior que o menor grupo ({menor_grupo} áudios)"
        )

    sample = (
        df.groupby("accent", group_keys=False)
        .sample(n=n_per_accent, random_state=random_state)
        .reset_index(drop=True)
    )

    destination = INTERIM_DIR / f"cv_sample_{n_per_accent}.parquet"
    sample.to_parquet(destination, index=False)
    _register_provenance(
        {
            "source_file": source.name,
            "target_file": destination.name,
            "n_per_accent": n_per_accent,
            "random_state": random_state,
            "rows": len(sample),
            "accents": sample["accent"].value_counts().to_dict(),
            "decisions": ["Amostragem estratificada: mesmo número de áudios por região"],
            "sampled_at": datetime.now().isoformat(),
        }
    )
    return sample


def extract_sample_clips(sample: pd.DataFrame, tar_path: Path | None = None) -> Path:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    needed = {Path(p).name for p in sample["file_path"]}
    missing = {name for name in needed if not (CLIPS_DIR / name).exists()}
    if not missing:
        return CLIPS_DIR

    tar_path = tar_path or find_tar_file()
    extracted = 0
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = Path(member.name).name
            if name in missing:
                with tar.extractfile(member) as src, (CLIPS_DIR / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                missing.remove(name)
                extracted += 1
                if not missing:
                    break
    print(f"{extracted} áudios extraídos em {CLIPS_DIR} ({len(missing)} não encontrados).")
    return CLIPS_DIR


def attach_speaker_ids(
    sample_path: Path | None = None,
    tar_path: Path | None = None,
) -> pd.DataFrame:
    sample_path = sample_path or INTERIM_DIR / "cv_sample_100.parquet"
    sample = pd.read_parquet(sample_path)
    if "client_id" in sample.columns:
        return sample

    validated = pd.read_csv(
        ensure_validated_tsv(tar_path),
        sep="\t",
        usecols=["client_id", "path"],
        low_memory=False,
    )
    validated["path"] = validated["path"].astype(str).str.strip()
    validated = validated.drop_duplicates("path")

    merged = sample.merge(validated, left_on="file_path", right_on="path", how="left")
    merged = merged.drop(columns="path")
    missing = int(merged["client_id"].isna().sum())
    if missing:
        raise ValueError(f"{missing} áudios da amostra não encontrados no validated.tsv")

    merged.to_parquet(sample_path, index=False)
    _register_provenance(
        {
            "source_file": "validated.tsv",
            "target_file": sample_path.name,
            "rows": len(merged),
            "speakers": merged.groupby("accent")["client_id"].nunique().to_dict(),
            "decisions": [
                "Inclusão do client_id (falante) na amostra existente, cruzando pelo nome do arquivo",
                "Amostra não foi sorteada de novo: as transcrições já feitas continuam válidas",
            ],
            "transformed_at": datetime.now().isoformat(),
        }
    )
    return merged


def speakers_per_group(
    df: pd.DataFrame,
    group_col: str = "accent",
    speaker_col: str = "client_id",
) -> pd.DataFrame:
    rows = []
    for group, g in df.groupby(group_col):
        counts = g[speaker_col].value_counts()
        rows.append(
            {
                group_col: group,
                "n_audios": len(g),
                "n_falantes": int(counts.size),
                "audios_maior_falante": int(counts.iloc[0]),
                "pct_maior_falante": counts.iloc[0] / len(g),
            }
        )
    return pd.DataFrame(rows).sort_values("n_falantes").reset_index(drop=True)


def _register_provenance(data: dict) -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    with (INTERIM_DIR / "proveniencia.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(data, ensure_ascii=False) + "\n")
