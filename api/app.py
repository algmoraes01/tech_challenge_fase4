from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import config
from api.monitoring import TimerMiddleware, resumo_monitoramento
from src.inference import carregar_artifacts, prever_fechamentos_futuros

_model = None
_scaler = None
_meta = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _scaler, _meta
    _model, _scaler, _meta = carregar_artifacts()
    yield


app = FastAPI(
    title="Tech Challenge Fase 4 - Previsão de Ações",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(TimerMiddleware)


class PredictRequest(BaseModel):
    precos_fechamento: list[float] = Field(
        ...,
        description="Série histórica de preços de fechamento (ordem cronológica)",
    )
    dias_previsao: int = Field(
        1,
        ge=1,
        le=5,
        description="Quantidade de fechamentos futuros a prever (1 a 5)",
    )


class PredictResponse(BaseModel):
    symbol: str
    previsao_fechamento: float
    previsoes_fechamento: list[float]
    lookback_utilizado: int
    dias_previsao: int


@app.get("/health")
def health():
    return {"status": "ok", "symbol": config.SYMBOL}


@app.get("/monitoring")
def monitoring():
    return resumo_monitoramento()


@app.get("/model/info")
def model_info():
    if not _meta:
        raise HTTPException(status_code=503, detail="Modelo ainda não carregado")
    return _meta


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    lookback = _meta.get("lookback", config.LOOKBACK)
    try:
        previsoes = prever_fechamentos_futuros(
            _scaler,
            _model,
            body.precos_fechamento,
            lookback,
            body.dias_previsao,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    return PredictResponse(
        symbol=_meta.get("symbol", config.SYMBOL),
        previsao_fechamento=previsoes[0],
        previsoes_fechamento=previsoes,
        lookback_utilizado=lookback,
        dias_previsao=body.dias_previsao,
    )
