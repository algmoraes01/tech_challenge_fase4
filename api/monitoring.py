import time
from collections import deque

import psutil
from starlette.middleware.base import BaseHTTPMiddleware

_historico_tempo: deque[float] = deque(maxlen=100)


def registrar_tempo(segundos: float):
    _historico_tempo.append(segundos)


def resumo_monitoramento() -> dict:
    tempos = list(_historico_tempo)
    cpu = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory()
    dados = {
        "requisicoes_registradas": len(tempos),
        "cpu_percent": cpu,
        "memoria_percent": mem.percent,
        "memoria_usada_mb": round(mem.used / (1024 * 1024), 2),
    }
    if tempos:
        dados["tempo_resposta_medio_ms"] = round(sum(tempos) / len(tempos) * 1000, 2)
        dados["tempo_resposta_ultimo_ms"] = round(tempos[-1] * 1000, 2)
    return dados


class TimerMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        inicio = time.perf_counter()
        response = await call_next(request)
        registrar_tempo(time.perf_counter() - inicio)
        return response
