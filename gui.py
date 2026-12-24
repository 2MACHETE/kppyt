import queue
import threading
import traceback

from pathlib import Path

import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

from config import (
    ROOT_DIR,
    TRAIN_DIR,
    TEST_DIR,
    MODEL_PATH
)

from emotion_model import EmotionCNN
from translator import EmotionTranslator


class EmotionApp:
    def __init__(self, root):
        self.root = root

        self.root.title(
            "Сухочев бИЦ-241 Распознавание лиц CNN"
        )

        self.root.geometry("1040x820")
        self.root.minsize(900, 700)

        self.recognizer = EmotionCNN()
        self.translator = EmotionTranslator()

        self.train_dir = Path(TRAIN_DIR)
        self.test_dir = Path(TEST_DIR)
        self.model_path = Path(MODEL_PATH)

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
            text="Работа с изображением",
            padding=12
        )

        actions_frame.grid(
            row=1,
            column=1,
            sticky="new"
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
            pady=(14, 10)
        )

        output_frame.columnconfigure(0, weight=1)

        self.output = tk.Text(
            output_frame,
            height=5,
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
            "Загрузите фотографию и нажмите 'Определить'.\n"
            "Модель должна быть предварительно обучена!!"
        )

        self.output.configure(
            state="disabled"
        )

        service_frame = ttk.LabelFrame(
            container,
            text="Настройки / сервис",
            padding=12
        )

        service_frame.grid(
            row=3,
            column=0,
            columnspan=2,
            sticky="ew"
        )

        service_frame.columnconfigure(1, weight=1)

        self.train_button = ttk.Button(
            service_frame,
            text="Обучить модель",
            style="Action.TButton",
            command=self.on_train
        )

        self.train_button.grid(
            row=0,
            column=0,
            sticky="w",
            padx=(0, 10),
            pady=(0, 10)
        )

        self.test_button = ttk.Button(
            service_frame,
            text="Проверка на тестовых данных",
            style="Action.TButton",
            command=self.on_evaluate
        )

        self.test_button.grid(
            row=0,
            column=2,
            sticky="e",
            pady=(0, 10)
        )

        ttk.Label(
            service_frame,
            text="Данные для обучения:"
        ).grid(
            row=1,
            column=0,
            sticky="w",
            pady=4
        )

        self.train_path_label = ttk.Label(
            service_frame,
            text=str(self.train_dir),
            wraplength=600
        )

        self.train_path_label.grid(
            row=1,
            column=1,
            sticky="ew",
            padx=8,
            pady=4
        )

        self.choose_train_button = ttk.Button(
            service_frame,
            text="Выбрать папку",
            command=self.on_select_train_dir
        )

        self.choose_train_button.grid(
            row=1,
            column=2,
            sticky="e",
            pady=4
        )

        ttk.Label(
            service_frame,
            text="Тестовые данные:"
        ).grid(
            row=2,
            column=0,
            sticky="w",
            pady=4
        )

        self.test_path_label = ttk.Label(
            service_frame,
            text=str(self.test_dir),
            wraplength=600
        )

        self.test_path_label.grid(
            row=2,
            column=1,
            sticky="ew",
            padx=8,
            pady=4
        )

        self.choose_test_button = ttk.Button(
            service_frame,
            text="Выбрать папку",
            command=self.on_select_test_dir
        )

        self.choose_test_button.grid(
            row=2,
            column=2,
            sticky="e",
            pady=4
        )

        ttk.Label(
            service_frame,
            text="Файл модели:"
        ).grid(
            row=3,
            column=0,
            sticky="w",
            pady=4
        )

        self.model_path_label = ttk.Label(
            service_frame,
            text=str(self.model_path),
            wraplength=600
        )

        self.model_path_label.grid(
            row=3,
            column=1,
            sticky="ew",
            padx=8,
            pady=4
        )

        self.choose_model_button = ttk.Button(
            service_frame,
            text="Выбрать .keras",
            command=self.on_select_model
        )

        self.choose_model_button.grid(
            row=3,
            column=2,
            sticky="e",
            pady=4
        )

        self.action_buttons = [
            self.load_button,
            self.detect_button,
            self.train_button,
            self.test_button,
            self.choose_train_button,
            self.choose_test_button,
            self.choose_model_button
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

    def _get_initial_directory(self, path):
        path = Path(path)

        if path.is_file():
            path = path.parent

        if not path.exists():
            path = Path(ROOT_DIR)

        return str(path)

    def on_select_train_dir(self):
        selected = filedialog.askdirectory(
            title="Выберите папку с обучающими данными",
            initialdir=self._get_initial_directory(
                self.train_dir
            )
        )

        if not selected:
            return

        self.train_dir = Path(selected)

        self.recognizer.set_train_dir(
            self.train_dir
        )

        self.train_path_label.configure(
            text=str(self.train_dir)
        )

        self._set_output(
            f"Выбрана папка для обучения:\n{self.train_dir}"
        )

    def on_select_test_dir(self):
        selected = filedialog.askdirectory(
            title="Выберите папку с тестовыми данными",
            initialdir=self._get_initial_directory(
                self.test_dir
            )
        )

        if not selected:
            return

        self.test_dir = Path(selected)

        self.recognizer.set_test_dir(
            self.test_dir
        )

        self.test_path_label.configure(
            text=str(self.test_dir)
        )

        self._set_output(
            f"Выбрана папка с тестовыми данными:\n{self.test_dir}"
        )

    def on_select_model(self):
        selected = filedialog.askopenfilename(
            title="Выберите модель Keras",
            initialdir=self._get_initial_directory(
                self.model_path
            ),
            filetypes=[
                ("Модели Keras", "*.keras"),
                ("Все файлы", "*.*")
            ]
        )

        if not selected:
            return

        try:
            self.model_path = Path(selected)

            self.recognizer.set_model_path(
                self.model_path
            )

            self.model_path_label.configure(
                text=str(self.model_path)
            )

            self._set_output(
                f"Выбрана модель:\n{self.model_path}\n"
                "Модель будет загружена при следующем "
                "распознавании или тестировании."
            )

        except Exception as error:
            self._set_output(
                f"Ошибка выбора модели:\n{error}"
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
                "Нажмите 'Определить'."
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
                "Сначала загрузите изображение"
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
                        "Подробности находятся в консоли"
                    )

                    print(
                        f"[GUI] Ошибка операции {task_name}: {result}",
                        flush=True
                    )

                elif task_name == "detect":
                    self._set_output(result)

                elif task_name == "train":
                    self._set_output(
                        "Обучение завершено.\n"
                        f"Модель сохранена:\n{self.model_path}"
                    )

                elif task_name == "evaluate":
                    self._set_output(
                        "Проверка завершена\n"
                        "Метрики и матрица ошибок выведены в консоль"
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