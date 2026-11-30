from datetime import datetime
import json
from pathlib import Path
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "coraa"
INTERIM_DIR = Path(__file__).resolve().parents[1] / "data" / "interim" / "coraa"
SPLITS = ("dev", "test")
TARGET_COLUMNS = ["file_path", "variety", "accent", "text"]
MIN_WORDS = 4


def load_raw_data(split: str) -> Path:
    file_path = RAW_DIR / f"metadata_{split}_final.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")
    return file_path


def clean_coraa_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df[TARGET_COLUMNS].copy()
    for col in TARGET_COLUMNS:
        if df_clean[col].dtype == "object":
            df_clean[col] = df_clean[col].astype(str).str.strip()

    df_clean = df_clean.replace(r"^\s*$", pd.NA, regex=True).dropna(subset=TARGET_COLUMNS)
    df_clean = df_clean[df_clean["variety"] == "pt_br"]
    df_clean = df_clean[df_clean["accent"] != "Misc."]
    df_clean = df_clean[df_clean["text"].apply(lambda text: len(text.split()) >= MIN_WORDS)]
    return df_clean


def save_interim_data(df: pd.DataFrame, split: str) -> Path:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    destination = INTERIM_DIR / f"coraa_{split}_prepared.parquet"
    df.to_parquet(destination, index=False)
    return destination


def register_provenance(
    source_file: Path,
    target_file: Path,
    rows_before: int,
    rows_after: int,
) -> None:
    provenance_data = {
        "source_file": source_file.name,
        "target_file": target_file.name,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "removed_rows": rows_before - rows_after,
        "decisions": [
            "Seleção das colunas: file_path, variety, accent, text",
            "Remoção de espaços em branco (strip) e valores nulos",
            "Remoção dos registros com sotaque 'Misc.'",
            f"Filtragem da coluna text para frases com pelo menos {MIN_WORDS} palavras (split)",
            "Exportação para formato Parquet",
        ],
        "transformed_at": datetime.now().isoformat(),
    }
    provenance_file = INTERIM_DIR / "proveniencia.jsonl"
    with provenance_file.open("a", encoding="utf-8") as file:
        file.write(json.dumps(provenance_data, ensure_ascii=False) + "\n")


def transform_split(split: str) -> Path:
    raw_path = load_raw_data(split)
    df_raw = pd.read_csv(raw_path)
    df_clean = clean_coraa_dataframe(df_raw)
    target_path = save_interim_data(df_clean, split)
    register_provenance(raw_path, target_path, len(df_raw), len(df_clean))
    return target_path


def transform_all() -> list[Path]:
    return [transform_split(split) for split in SPLITS]


if __name__ == "__main__":
    transform_all()
