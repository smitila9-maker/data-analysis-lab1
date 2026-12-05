import tkinter as tk
from tkinter import ttk, messagebox
import queue
import threading
from src.desktop.client import ApiClient, ApiError


class App(tk.Tk):
    def __init__(self, client):
        super().__init__()
        self.client = client
        self.results = queue.Queue()

        self.title("Сервис предсказания высоты полета")
        self.geometry("600x550")

        # --- Блок с полями ввода для /predict ---
        frame_predict = ttk.LabelFrame(self, text="Данные для предсказания")
        frame_predict.pack(fill="x", padx=12, pady=8)

        # Создаем поля
        self.entries = {}
        fields = [
            ("origin", "Аэропорт (KORD):"),
            ("typecode", "Тип самолета (B738):"),
            ("month", "Месяц (1-12):"),
            ("day_of_week", "День недели (0-6):"),
            ("callsign_len", "Длина позывного:"),
            ("latitude_1", "Широта:"),
            ("longitude_1", "Долгота:"),
        ]

        for i, (key, label) in enumerate(fields):
            ttk.Label(frame_predict, text=label).grid(
                row=i, column=0, sticky="w", padx=5, pady=2
            )
            entry = ttk.Entry(frame_predict, width=20)
            entry.grid(row=i, column=1, padx=5, pady=2)
            self.entries[key] = entry

        # --- Блок с полем группы ---
        frame_group = ttk.Frame(self)
        frame_group.pack(fill="x", padx=12, pady=8)
        ttk.Label(frame_group, text="Группа (аэропорт) для статистики:").pack(
            side="left"
        )
        self.group_entry = ttk.Entry(frame_group, width=15)
        self.group_entry.insert(0, "KORD")
        self.group_entry.pack(side="left", padx=5)

        # --- Кнопки ---
        frame_buttons = ttk.Frame(self)
        frame_buttons.pack(fill="x", padx=12, pady=5)

        self.btn_health = ttk.Button(
            frame_buttons, text="Проверить сервер", command=self.on_health
        )
        self.btn_health.pack(side="left", padx=5)

        self.btn_stats = ttk.Button(
            frame_buttons, text="Статистика группы", command=self.on_stats
        )
        self.btn_stats.pack(side="left", padx=5)

        self.btn_top = ttk.Button(
            frame_buttons, text="Топ признаков", command=self.on_top
        )
        self.btn_top.pack(side="left", padx=5)

        self.btn_predict = ttk.Button(
            frame_buttons, text="Предсказать", command=self.on_predict
        )
        self.btn_predict.pack(side="left", padx=5)

        # --- Область ответа ---
        self.text_output = tk.Text(self, height=15, width=70)
        self.text_output.pack(padx=12, pady=8)

        # --- Строка состояния ---
        self.status = ttk.Label(self, text="Готово", anchor="w", relief="sunken")
        self.status.pack(fill="x", side="bottom")

        # Запускаем цикл проверки очереди
        self.after(100, self.poll)

    def _run_async(self, func, *args):
        """Вспомогательный метод: отключает кнопки и запускает поток."""
        for btn in (self.btn_health, self.btn_stats, self.btn_top, self.btn_predict):
            btn.config(state="disabled")
        self.status.config(text="Запрос отправлен...")
        threading.Thread(target=self._worker, args=(func, args), daemon=True).start()

    def _worker(self, func, args):
        """Выполняется в отдельном потоке."""
        try:
            result = func(*args)
            self.results.put(("ok", result))
        except ApiError as error:
            self.results.put(("error", str(error)))
        except Exception as e:
            self.results.put(("error", f"Непредвиденная ошибка: {e}"))

    def poll(self):
        """Проверяет очередь и обновляет интерфейс (в главном потоке)."""
        while not self.results.empty():
            kind, payload = self.results.get()
            # Включаем кнопки обратно
            for btn in (
                self.btn_health,
                self.btn_stats,
                self.btn_top,
                self.btn_predict,
            ):
                btn.config(state="normal")

            if kind == "ok":
                self.status.config(text="Успешно")
                self.text_output.delete(1.0, tk.END)
                self.text_output.insert(tk.END, str(payload))
            else:
                self.status.config(text="Ошибка")
                self.text_output.delete(1.0, tk.END)
                self.text_output.insert(tk.END, payload)

        self.after(100, self.poll)

    # --- Обработчики кнопок ---
    def on_health(self):
        self._run_async(self.client.health)

    def on_stats(self):
        group = self.group_entry.get().strip()
        self._run_async(self.client.group_stats, group)

    def on_top(self):
        self._run_async(self.client.top_features, 5)

    def on_predict(self):
        try:
            # Собираем данные из полей, проверяя типы
            data = {
                "origin": self.entries["origin"].get().strip(),
                "typecode": self.entries["typecode"].get().strip(),
                "month": int(self.entries["month"].get()),
                "day_of_week": int(self.entries["day_of_week"].get()),
                "callsign_len": int(self.entries["callsign_len"].get()),
                "latitude_1": float(self.entries["latitude_1"].get()),
                "longitude_1": float(self.entries["longitude_1"].get()),
            }
            self._run_async(self.client.predict, data)
        except ValueError:
            messagebox.showerror(
                "Ошибка ввода", "Проверьте, что числовые поля содержат числа!"
            )


if __name__ == "__main__":
    app = App(ApiClient())
    app.mainloop()
