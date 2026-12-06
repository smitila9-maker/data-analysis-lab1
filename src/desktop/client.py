import httpx
import os


class ApiError(Exception):
    pass


class ApiClient:
    def __init__(self, base_url=None, timeout=5.0):
        # Если base_url не передан, берем из окружения или ставим дефолт
        if base_url is None:
            base_url = os.getenv("API_URL", "http://127.0.0.1:8000")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method, path, **kwargs):
        """Универсальный метод для отправки запросов."""
        url = self.base_url + path
        try:
            response = httpx.request(method, url, timeout=self.timeout, **kwargs)
        except httpx.ConnectError:
            message = (
                f"Сервер {self.base_url} недоступен. Запустите сервис, см. README."
            )
            raise ApiError(message) from None
        except httpx.TimeoutException:
            raise ApiError(f"Сервер не ответил за {self.timeout:.0f} с") from None

        # Если сервер вернул ошибку (4xx или 5xx)
        if response.status_code >= 400:
            detail = response.json().get("detail", "")
            # Если FastAPI вернул список ошибок (валидация Pydantic)
            if isinstance(detail, list):
                detail = "неверные поля: " + ", ".join(
                    str(item["loc"][-1]) for item in detail
                )
            code = response.status_code
            raise ApiError(f"Ошибка {code}: {detail}")

        return response.json()

    def health(self):
        """Проверка статуса сервера."""
        return self._request("GET", "/health")

    def group_stats(self, group_name):
        """Статистика по группе."""
        return self._request("GET", f"/groups/{group_name}/stats")

    def top_features(self, limit=5):
        """Топ признаков."""
        return self._request("GET", f"/features/top?limit={limit}")

    def predict(self, data):
        """Предсказание модели."""
        return self._request("POST", "/predict", json=data)
