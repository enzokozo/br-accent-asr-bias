# Viés de reconhecimento de voz com sotaques brasileiros

Avaliação do desempenho de sistemas abertos de transcrição automática de fala (ASR) entre sotaques e regiões do português brasileiro.

Trabalho final da disciplina **Informática e Sociedade** (UNIFEI).

## Objetivo

Verificar se modelos abertos de ASR erram mais para falantes de determinadas regiões do Brasil. Para isso, comparamos três modelos (`wav2vec2-pt`, `whisper-small` e `whisper-large-v3-turbo`) em duas bases públicas: **CORAA ASR v1.1** (fala espontânea) e **Common Voice 27.0** (fala lida). A comparação é feita pela Taxa de Erro de Palavra (WER), com intervalo de confiança de 95% via bootstrap.

## Equipe

| Nome | Matrícula |
|---|---|
| Enzo Kozonoe | 2022010384 |
| Felipe Medeiros Loiola | 2024001188 |
| Lucas Maciel Gonçalves Aguiar | 2023001174 |
| Pedro Lucas Crisp | 2022003272 |
| Rafael Cardoso de Azevedo | 2022002918 |

## Como rodar

O projeto usa **Python 3.11**.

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

Para baixar os arquivos do CORAA pelo Hugging Face, crie um arquivo `.env` na raiz do projeto com `HF_TOKEN=seu_token`. O Common Voice é baixado do Mozilla Data Collective com uma chave de API pessoal (instruções no notebook 02).

As transcrições já estão em `data/processed/`. Para reproduzir só a análise, basta rodar o notebook 05, sem baixar áudio nem modelos.

## Estrutura do repositório

```text
br-accent-asr-bias/
├── data/
│   ├── raw/                  # Áudios e metadados brutos (ignorados pelo Git)
│   ├── reference/            # Mapeamento manual dos sotaques do Common Voice para regiões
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
│   ├── sample.py                   # Amostragem estratificada do CORAA (200 por sotaque)
│   ├── transcribe.py               # Transcrição com checkpoint para todos os modelos
│   ├── normalize_text.py           # Normalização de texto em PT-BR para WER
│   └── evaluate.py                 # WER de corpus, IC 95% (por áudio ou por falante) e alucinações
├── requirements.txt
└── README.md
```

## Resumo da metodologia

1. **Bases e amostras (semente fixa `42`):**
   - Nas duas bases, só entram frases com **pelo menos 4 palavras**.
   - **CORAA ASR v1.1:** 4 sotaques (`Recife`, `Minas Gerais`, `São Paulo (cap.)` e `São Paulo (int.)`), com **200 áudios por sotaque** (800 no total).
   - **Common Voice 27.0:** 171 rótulos revisados em `data/reference/sotaques_mapeamento.csv` (108 mapeados para as 5 regiões do Brasil: `Sul`, `Sudeste`, `Nordeste`, `Norte` e `Centro-Oeste`), com **100 áudios por região** (500 no total).
2. **Modelos avaliados:**
   - `wav2vec2-pt` (`jonatasgrosman/wav2vec2-large-xlsr-53-portuguese`)
   - `whisper-small` (`openai/whisper-small`)
   - `whisper-large-v3-turbo` (`openai/whisper-large-v3-turbo`)
3. **Métricas:**
   - Referência e transcrição passam pela mesma normalização (`src/normalize_text.py`).
   - Em `notebooks/05_final_analysis.ipynb`, calculamos a WER de corpus com IC 95% (bootstrap com 1.000 reamostragens), a razão de desigualdade entre o pior e o melhor grupo e a taxa de falha grave (`WER >= 50%`).
   - Quando a amostra tem o identificador do falante (`client_id`, só no Common Voice), o bootstrap reamostra falantes inteiros, e uma análise de sensibilidade limita cada falante a 10 áudios.

## Resultados

Valores do notebook 05 (WER de corpus). No Common Voice, 41 dos 500 áudios foram descartados por terem menos de 4 palavras.

| Base | Modelo | WER geral | Melhor grupo | Pior grupo | Pior / melhor |
|---|---|---|---|---|---|
| CORAA | wav2vec2-pt | 58,3% | Recife (52,6%) | São Paulo (int.) (66,6%) | 1,27× |
| CORAA | whisper-small | 38,6% | Minas Gerais (30,0%) | São Paulo (int.) (55,9%) | 1,86× |
| CORAA | whisper-large-v3-turbo | 24,2% | São Paulo (cap.) (18,0%) | São Paulo (int.) (34,3%) | 1,90× |
| Common Voice | wav2vec2-pt | 25,1% | Sudeste (14,2%) | Norte (43,8%) | 3,09× |
| Common Voice | whisper-small | 16,5% | Centro-Oeste (6,7%) | Norte (28,1%) | 4,20× |
| Common Voice | whisper-large-v3-turbo | 7,6% | Sudeste (3,2%) | Norte (14,9%) | 4,66× |

### Leitura

- **Modelos maiores erram menos, mas a desigualdade não diminui.** Do `wav2vec2-pt` ao `whisper-large-v3-turbo`, a WER geral cai para menos da metade nas duas bases, enquanto a razão entre o pior e o melhor grupo se mantém ou aumenta.
- **Fala espontânea é muito mais difícil que fala lida.** O mesmo modelo erra de 2,3 a 3,2 vezes mais no CORAA do que no Common Voice.
- **No Common Voice, o Norte foi o pior grupo nos três modelos**, e Sudeste e Centro-Oeste ficaram entre os melhores.
- **No CORAA, o interior de São Paulo foi o pior grupo nos três modelos.** Isso não contradiz o Common Voice, por três motivos:
  1. Cada sotaque do CORAA vem de um acervo diferente (ALIP para o interior de SP, SP2010 para a capital, C-ORAL-BRASIL I para Minas Gerais e NURC-Recife para Recife), com épocas, condições de gravação e tipos de entrevista próprios. Parte da diferença pode vir do acervo, e não do sotaque.
  2. O CORAA não tem falantes do Norte nem do Sul, e três dos quatro grupos são do Sudeste. A única comparação regional possível é Recife contra o Sudeste.
  3. Nessa comparação, Recife teve WER maior que a capital paulista e Minas Gerais nos dois modelos Whisper, a mesma direção vista no Common Voice. O `wav2vec2-pt` é a exceção.
- Em resumo: no Common Voice, onde todos leem frases parecidas em condições semelhantes, aparece um padrão regional, com o Norte pior. No CORAA, o pior grupo é definido sobretudo pelo acervo de origem, então esse resultado não deve ser lido como efeito do sotaque do interior paulista.

### Limitações

- **Poucos falantes no Norte e no Centro-Oeste (Common Voice).** Depois dos filtros, só havia 127 áudios do Norte e 119 do Centro-Oeste, e 100 de cada entraram na amostra. No arquivo de mapeamento, um único rótulo de sotaque ("Região Norte - Pará") responde por 62 dos áudios validados do Norte, e outro ("Mato Grosso") por 70 do Centro-Oeste, o que indica poucas pessoas por trás desses grupos. Enquanto o `client_id` não for acrescentado à amostra (`attach_speaker_ids()`, notebook 02 ou 04), o intervalo de confiança reamostra áudios e subestima a incerteza nessas regiões.
- **Sotaque e acervo se confundem no CORAA**, e os metadados do CORAA não identificam o falante, então lá o bootstrap é sempre por áudio.
- **Amostra do Common Voice preparada com 3+ palavras.** `cv_prepared.parquet` e `cv_sample_100.parquet` foram gerados antes da regra de 4 palavras. Para não refazer as transcrições, as frases de 3 palavras são descartadas na avaliação (`src/evaluate.py`): saem 41 dos 500 áudios, e cada região fica com um pouco menos de 100.
- **Amostras de tamanhos diferentes:** 200 áudios por grupo no CORAA e 100 no Common Voice, limitado pelo tamanho dos menores grupos regionais.
