import queue
import threading
import traceback

from pathlib import Path

import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

from emotion_model import EmotionCNN
from translator import EmotionTranslator


class EmotionApp:
    def __init__(self, root):
        self.root = root

        self.root.title(
            "курсяк"
        )

        self.root.geometry("940x680")
        self.root.minsize(780, 580)

        self.recognizer = EmotionCNN()
        self.translator = EmotionTranslator()

        self.current_image_path = None
        self.preview_image = None

        self.task_queue = queue.Queue()
        self.busy = False

        self._build_interface()

        self.root.after(
            100,
            self._poll_tasks
        )

    def _build_interface(self):
        style = ttk.Style()

        style.configure(
            "Title.TLabel",
            font=("Segoe UI", 18, "bold")
        )

        style.configure(
            "Action.TButton",
            font=("Segoe UI", 10),
            padding=8
        )

        container = ttk.Frame(
            self.root,
            padding=16
        )

        container.pack(
            fill="both",
            expand=True
        )

        container.columnconfigure(0, weight=3)
        container.columnconfigure(1, weight=1)
        container.rowconfigure(1, weight=1)

        title = ttk.Label(
            container,
            text="Система оценки эмоций по лицу",
            style="Title.TLabel"
        )

        title.grid(
            row=0,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(0, 14)
        )

        preview_frame = ttk.LabelFrame(
            container,
            text="Загруженное изображение",
            padding=10
        )

        preview_frame.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=(0, 12)
        )

        preview_frame.rowconfigure(0, weight=1)
        preview_frame.columnconfigure(0, weight=1)

        self.preview_label = ttk.Label(
            preview_frame,
            text="Выберите фотографию для анализа",
            anchor="center",
            justify="center"
        )

        self.preview_label.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        actions_frame = ttk.LabelFrame(
            container,
            text="Действия",
            padding=12
        )

        actions_frame.grid(
            row=1,
            column=1,
            sticky="new"
        )

        self.train_button = ttk.Button(
            actions_frame,
            text="Обучить модель",
            style="Action.TButton",
            command=self.on_train
        )

        self.train_button.pack(
            fill="x",
            pady=5
        )

        self.load_button = ttk.Button(
            actions_frame,
            text="Загрузить фото",
            style="Action.TButton",
            command=self.on_load_photo
        )

        self.load_button.pack(
            fill="x",
            pady=5
        )

        self.detect_button = ttk.Button(
            actions_frame,
            text="Определить",
            style="Action.TButton",
            command=self.on_detect
        )

        self.detect_button.pack(
            fill="x",
            pady=5
        )

        self.test_button = ttk.Button(
            actions_frame,
            text="Проверить на test",
            style="Action.TButton",
            command=self.on_evaluate
        )

        self.test_button.pack(
            fill="x",
            pady=5
        )

        output_frame = ttk.LabelFrame(
            container,
            text="Результат",
            padding=10
        )

        output_frame.grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(14, 0)
        )

        output_frame.columnconfigure(0, weight=1)

        self.output = tk.Text(
            output_frame,
            height=6,
            wrap="word",
            font=("Segoe UI", 10)
        )

        self.output.grid(
            row=0,
            column=0,
            sticky="ew"
        )

        self.output.insert(
            "1.0",
            "Загрузите фотографию и нажмите 'Определить'\n"
            "Модель должна быть предварительно обучена!!"
        )

        self.output.configure(
            state="disabled"
        )

        self.action_buttons = [
            self.train_button,
            self.load_button,
            self.detect_button,
            self.test_button
        ]

    def _set_output(self, message):
        self.output.configure(
            state="normal"
        )

        self.output.delete(
            "1.0",
            "end"
        )

        self.output.insert(
            "1.0",
            message
        )

        self.output.configure(
            state="disabled"
        )

    def on_load_photo(self):
        selected_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                (
                    "Изображения",
                    "*.jpg *.jpeg *.png *.bmp *.gif"
                ),
                (
                    "Все файлы",
                    "*.*"
                )
            ]
        )

        if not selected_path:
            return

        try:
            with Image.open(selected_path) as source:
                preview = source.convert("RGB")

            preview.thumbnail(
                (620, 430),
                Image.Resampling.LANCZOS
            )

            self.preview_image = ImageTk.PhotoImage(
                preview
            )

            self.preview_label.configure(
                image=self.preview_image,
                text=""
            )

            self.current_image_path = selected_path

            self._set_output(
                f"Загружен файл: {Path(selected_path).name}\n"
                "Нажмите «Определить»."
            )

        except Exception as error:
            self._set_output(
                f"Не удалось открыть изображение: {error}"
            )

    def on_train(self):
        self._start_task(
            "train",
            self.recognizer.train_model
        )

    def on_evaluate(self):
        self._start_task(
            "evaluate",
            self.recognizer.evaluate_test
        )

    def on_detect(self):
        if not self.current_image_path:
            self._set_output(
                "Сначала загрузите изображение."
            )
            return

        image_path = self.current_image_path

        def detect():
            class_name, confidence, note = (
                self.recognizer.predict_image(image_path)
            )

            emotion_ru = self.translator.to_russian(
                class_name
            )

            return (
                f"Предполагаемое выражение лица: {emotion_ru}\n"
                f"Уверенность модели: {confidence:.1%}\n\n"
                f"{note}\n\n"
            )

        self._start_task(
            "detect",
            detect
        )

    def _start_task(self, task_name, function):
        if self.busy:
            return

        self.busy = True

        for button in self.action_buttons:
            button.configure(
                state="disabled"
            )

        print(
            f"\n[GUI] Запущена операция: {task_name}",
            flush=True
        )

        def worker():
            try:
                result = function()

                self.task_queue.put(
                    (task_name, True, result)
                )

            except Exception as error:
                traceback.print_exc()

                self.task_queue.put(
                    (task_name, False, str(error))
                )

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

    def _poll_tasks(self):
        try:
            while True:
                task_name, succeeded, result = (
                    self.task_queue.get_nowait()
                )

                self.busy = False

                for button in self.action_buttons:
                    button.configure(
                        state="normal"
                    )

                if not succeeded:
                    self._set_output(
                        "Операция завершилась с ошибкой:\n"
                        f"{result}\n"
                        "Подробности находятся в консоли."
                    )

                    print(
                        f"[GUI] Ошибка операции {task_name}: {result}",
                        flush=True
                    )

                elif task_name == "detect":
                    self._set_output(result)

                elif task_name == "train":
                    self._set_output(
                        "Обучение завершено. "
                        "Модель сохранена в файле emotion_cnn.keras."
                    )

                elif task_name == "evaluate":
                    self._set_output(
                        "Проверка завершена. "
                        "Метрики и матрица ошибок выведены в консоль."
                    )

                print(
                    f"[GUI] Операция завершена: {task_name}",
                    flush=True
                )

        except queue.Empty:
            pass

        self.root.after(
            100,
            self._poll_tasks
        )