# Viés de reconhecimento de voz com sotaques brasileiros

Avaliação do desempenho de sistemas abertos de transcrição automática de fala (ASR) entre variedades regionais do português brasileiro.

Trabalho final da disciplina **Informática e Sociedade** (UNIFEI).

## Objetivo

Investigar se modelos abertos de ASR apresentam desempenho desigual entre sotaques e regiões do Brasil. Comparamos três modelos (`wav2vec2-pt`, `whisper-small` e `whisper-large-v3-turbo`) em duas bases públicas complementares — **CORAA ASR v1.1** (fala espontânea) e **Common Voice 27.0** (fala lida) — usando a Taxa de Erro de Palavra (WER) com intervalo de confiança de 95% via bootstrap.

## Equipe

| Nome | Matrícula |
|---|---|
| Enzo Kozonoe | 2022010384 |
| Felipe Medeiros Loiola | 2024001188 |
| Lucas Maciel Gonçalves Aguiar | 2023001174 |
| Pedro Lucas Crisp | 2022003272 |
| Rafael Cardoso de Azevedo | 2022002918 |

## Configuração do ambiente

Requer **Python 3.11**.

```bash
git clone https://github.com/enzokozo/br-accent-asr-bias
cd br-accent-asr-bias
python -m venv .venv
```

Ative o ambiente virtual:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Mac / Linux:** `source .venv/bin/activate`

Instale as dependências:

```bash
pip install -r requirements.txt
```

Para baixar o CORAA do Hugging Face, crie um arquivo `.env` na raiz com `HF_TOKEN=seu_token`.

## Estrutura do repositório

```text
br-accent-asr-bias/
├── data/
│   ├── raw/                  # Áudios e metadados brutos (ignorados pelo Git)
│   ├── reference/            # Mapeamento explícito dos sotaques do Common Voice
│   ├── interim/              # Metadados limpos, amostras estratificadas e proveniencia.jsonl
│   └── processed/            # Transcrições geradas pelos modelos (.parquet)
├── notebooks/
│   ├── 01_coraa_download_and_transform.ipynb
│   ├── 02_common_voice_download_and_transform.ipynb
│   ├── 03_coraa_experiment.ipynb
│   ├── 04_common_voice_experiment.ipynb
│   └── 05_final_analysis.ipynb
├── src/
│   ├── download_coraa.py           # Download do CORAA v1.1 (Hugging Face)
│   ├── transform_coraa.py          # Limpeza e filtragem do CORAA
│   ├── transform_common_voice.py   # Limpeza, mapeamento regional e amostragem do Common Voice
│   ├── sample.py                   # Amostragem estratificada do CORAA
│   ├── transcribe.py               # Transcrição com checkpoint para todos os modelos
│   ├── normalize_text.py           # Normalização de texto PT-BR para WER
│   └── evaluate.py                 # Cálculo de WER de corpus, IC 95% e alucinações
├── results/                  # Tabelas e gráficos gerados localmente (ignorado pelo Git)
├── requirements.txt
└── README.md
```

## Pipeline e Metodologia

1. **Bases e amostras (semente fixa `42`):**
   - **CORAA ASR v1.1:** 4 sotaques (`Recife`, `Minas Gerais`, `São Paulo (cap.)`, `São Paulo (int.)`), **200 áudios por sotaque** (800 no total).
   - **Common Voice 27.0:** 171 rótulos auditados em `data/reference/sotaques_mapeamento.csv` (108 mapeados para as 5 regiões do Brasil: `Sul`, `Sudeste`, `Nordeste`, `Norte`, `Centro-Oeste`), **100 áudios por região** (500 no total).
2. **Modelos avaliados:**
   - `wav2vec2-pt` (`jonatasgrosman/wav2vec2-large-xlsr-53-portuguese`)
   - `whisper-small` (`openai/whisper-small`)
   - `whisper-large-v3-turbo` (`openai/whisper-large-v3-turbo`)
3. **Avaliação:**
   - Textos de referência e hipótese passam pela mesma normalização (`src/normalize_text.py`).
   - Métricas calculadas em `notebooks/05_final_analysis.ipynb`: WER de corpus com IC 95% (bootstrap, 1.000 reamostragens), razão de desigualdade (`pior / melhor`) e taxa de falha grave (`WER ≥ 50%`).
