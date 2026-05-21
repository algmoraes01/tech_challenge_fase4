# Tech Challenge — Fase 4

**Machine Learning Engineering · FIAP Pós-graduação**

Pipeline de previsão do preço de **fechamento** de ações com rede neural **LSTM**, avaliação por métricas de regressão e exposição do modelo em **API REST** (FastAPI), com deploy via **Docker**.

| | |
|---|---|
| **Autor** | André Luiz Gomes de Moraes |
| **Repositório** | [github.com/algmoraes01/tech_challenge_fase4](https://github.com/algmoraes01/tech_challenge_fase4) |
| **Vídeo de demonstração** | [https://youtu.be/SCfzvNWv7gI](https://youtu.be/SCfzvNWv7gI) |
| **Ativo analisado** | `DIS` (The Walt Disney Company) |
| **Fonte de dados** | [Yahoo Finance](https://finance.yahoo.com/) · biblioteca `yfinance` |
| **Período** | 2018-01-01 a 2024-07-20 |

---

## Visão geral

O projeto implementa o fluxo completo solicitado no Tech Challenge da Fase 4:

1. **Coleta e pré-processamento** — download histórico e preparação de sequências temporais (janela de 60 dias).
2. **Modelo LSTM** — treinamento com ajuste de hiperparâmetros e avaliação em validação e teste (**MAE**, **RMSE**, **MAPE**).
3. **Persistência** — modelo e scaler salvos em `artifacts/` para inferência.
4. **API** — endpoints para health check, metadados do modelo, previsão e monitoramento.
5. **Deploy** — container Docker com `docker-compose`.

---

## Stack

Python 3.11 · TensorFlow/Keras · scikit-learn · yfinance · FastAPI · Uvicorn · Docker

---

## Estrutura do repositório

```
tech_challenge_fase4/
├── config.py                 # parâmetros globais
├── train.py                    # pipeline de treino
├── src/
│   ├── data_loader.py          # coleta (yfinance)
│   ├── preprocess.py           # escalonamento e sequências
│   ├── lstm.py                 # arquitetura LSTM
│   ├── hyperparams.py          # grid de hiperparâmetros
│   ├── metrics.py              # MAE, RMSE, MAPE
│   └── inference.py            # carga do modelo e previsão
├── api/
│   ├── app.py                  # FastAPI
│   └── monitoring.py           # tempo de resposta e recursos
├── artifacts/                  # gerado pelo train.py
├── examples/                   # JSON de exemplo para /predict
├── Dockerfile
├── docker-compose.yml
└── docs/                       # roteiro e guias complementares
```

---

## Pré-requisitos

- Python 3.11+
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (para execução containerizada)

---

## Instalação

```bash
git clone https://github.com/algmoraes01/tech_challenge_fase4.git
cd tech_challenge_fase4
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Treinamento

```bash
python train.py
```

Arquivos gerados em `artifacts/`:

| Arquivo | Descrição |
|---------|-----------|
| `lstm_model.keras` | Modelo treinado |
| `scaler.joblib` | Escalonador MinMax |
| `model_meta.json` | Hiperparâmetros e métricas |
| `dados_coletados.csv` | Série histórica coletada |

O treino executa um grid em `lstm_units` e `batch_size`, seleciona a melhor configuração na validação e aplica **EarlyStopping** no treino final.

---

## API

### Execução local

```bash
uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
```

Documentação interativa: **http://127.0.0.1:8000/docs**

### Execução com Docker

Treine o modelo antes do build (a imagem inclui `artifacts/`):

```bash
python train.py
docker compose up --build -d
```

Parar o serviço:

```bash
docker compose down
```

### Endpoints

| Método | Rota | Descrição |
|--------|------|-----------|
| `GET` | `/health` | Status da API e símbolo configurado |
| `GET` | `/model/info` | Metadados, hiperparâmetros e métricas do treino |
| `POST` | `/predict` | Recebe histórico de fechamentos e retorna previsão(ões) |
| `GET` | `/monitoring` | Tempo de resposta, CPU e memória |

### Exemplo — `POST /predict`

Requisição (mínimo de **60** preços em `precos_fechamento`):

```json
{
  "precos_fechamento": [111.66, 110.53, 110.5, 109.86, 108.9, 108.29, 110.39, 111.41, 114.16, 103.3, 103.35, 103.7, 103.69, 103.73, 103.26, 100.73, 101.32, 101.2, 100.86, 100.97, 100.98, 98.66, 99.74, 100.41, 98.88, 99.68, 101.85, 100.73, 101.28, 99.49, 99.2, 99.53, 100.7, 98.87, 98.8, 98.11, 97.99, 99.51, 99.49, 99.82, 100.24, 99.96, 100.17, 100.15, 100.14, 97.32, 96.1, 96.05, 96.66, 96.05, 95.88, 95.57, 95.49, 95.12, 95.64, 95.39, 96.96, 95.82, 95.31, 94.28],
  "dias_previsao": 1
}
```

Resposta (ilustrativa):

```json
{
  "symbol": "DIS",
  "previsao_fechamento": 96.053,
  "previsoes_fechamento": [96.053],
  "lookback_utilizado": 60,
  "dias_previsao": 1
}
```

Exemplos prontos: [`examples/predict_exemplo.json`](examples/predict_exemplo.json) e [`examples/predict_tres_dias.json`](examples/predict_tres_dias.json).

---

## Configuração

Parâmetros principais em `config.py`:

| Parâmetro | Padrão | Função |
|-----------|--------|--------|
| `SYMBOL` | `DIS` | Ticker Yahoo Finance |
| `START_DATE` / `END_DATE` | 2018-01-01 / 2024-07-20 | Intervalo histórico |
| `LOOKBACK` | 60 | Dias usados em cada sequência |
| `TRAIN_RATIO` | 0.8 | Proporção treino / teste |

---

## Licença

Projeto acadêmico — FIAP, Tech Challenge Fase 4.
