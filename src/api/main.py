from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from src.api import service
from src.api.schemas import PredictIn, PredictOut


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Код, который выполняется при запуске сервера
    service.load()
    yield
    # Код, который выполняется при остановке (можно оставить пустым)


app = FastAPI(title="Сервис перелетов", lifespan=lifespan)


@app.get("/health")
def health():
    return service.health()


@app.post("/predict", response_model=PredictOut)
def predict_endpoint(item: PredictIn):
    if not service.model_ready():
        raise HTTPException(503, "Модель не загружена, проверьте README")

    # Передаем данные в сервис
    result = service.predict(item.model_dump())
    return result
