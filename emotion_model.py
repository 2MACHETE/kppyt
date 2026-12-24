import cv2
import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    EPOCHS,
    IMAGE_SIZE,
    MODEL_PATH,
    RANDOM_SEED,
    TEST_DIR,
    TRAIN_DIR,
    VALIDATION_SPLIT
)


class EmotionCNN:
    def __init__(self):
        self.model = None

        self.train_dir = Path(TRAIN_DIR)
        self.test_dir = Path(TEST_DIR)
        self.model_path = Path(MODEL_PATH)

        cascade_path = (
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        if self.face_cascade.empty():
            raise RuntimeError(
                "Не удалось загрузить каскад Хаара для поиска лица."
            )

    def set_train_dir(self, directory):
        self.train_dir = Path(directory)

    def set_test_dir(self, directory):
        self.test_dir = Path(directory)

    def set_model_path(self, model_path):
        model_path = Path(model_path)

        if model_path.suffix.lower() != ".keras":
            raise ValueError(
                "Файл модели должен иметь расширение .keras"
            )

        self.model_path = model_path

        # Сбрасываем загруженную модель, чтобы использовать выбранную.
        self.model = None

    def _check_dataset(self, directory):
        directory = Path(directory)

        if not directory.exists():
            raise FileNotFoundError(
                f"Не найдена папка датасета: {directory}"
            )

        actual_classes = {
            item.name
            for item in directory.iterdir()
            if item.is_dir()
        }

        expected_classes = set(CLASS_NAMES)

        if actual_classes != expected_classes:
            missing = sorted(expected_classes - actual_classes)
            extra = sorted(actual_classes - expected_classes)

            raise ValueError(
                f"Неверная структура {directory}. "
                f"Отсутствуют: {missing}; лишние: {extra}"
            )

        allowed_extensions = {
            ".jpg", ".jpeg", ".png", ".bmp", ".gif"
        }

        for class_name in CLASS_NAMES:
            class_dir = directory / class_name

            has_images = any(
                file.is_file()
                and file.suffix.lower() in allowed_extensions
                for file in class_dir.iterdir()
            )

            if not has_images:
                raise ValueError(
                    f"В папке нет изображений: {class_dir}"
                )

    def _load_directory(self, directory, shuffle):
        self._check_dataset(directory)

        return tf.keras.utils.image_dataset_from_directory(
            directory,
            labels="inferred",
            label_mode="int",
            class_names=list(CLASS_NAMES),
            color_mode="grayscale",
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            seed=RANDOM_SEED
        )

    def _build_model(self):
        layers = tf.keras.layers

        inputs = layers.Input(shape=(48, 48, 1))

        x = layers.Rescaling(1.0 / 255)(inputs)

        x = layers.RandomFlip("horizontal")(x)
        x = layers.RandomRotation(0.06)(x)
        x = layers.RandomZoom(0.08)(x)

        x = layers.Conv2D(
            32, 3,
            padding="same",
            activation="relu"
        )(x)

        x = layers.BatchNormalization()(x)

        x = layers.Conv2D(
            32, 3,
            padding="same",
            activation="relu"
        )(x)

        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)

        x = layers.Conv2D(
            64, 3,
            padding="same",
            activation="relu"
        )(x)

        x = layers.BatchNormalization()(x)

        x = layers.Conv2D(
            64, 3,
            padding="same",
            activation="relu"
        )(x)

        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.30)(x)

        x = layers.Conv2D(
            128, 3,
            padding="same",
            activation="relu"
        )(x)

        x = layers.BatchNormalization()(x)

        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.35)(x)

        x = layers.GlobalAveragePooling2D()(x)

        x = layers.Dense(
            128,
            activation="relu"
        )(x)

        x = layers.Dropout(0.40)(x)

        outputs = layers.Dense(
            len(CLASS_NAMES),
            activation="softmax"
        )(x)

        model = tf.keras.Model(
            inputs,
            outputs,
            name="fer2013_emotion_cnn"
        )

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=0.001
            ),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        return model

    def train_model(self):
        print(
            "\n[ОБУЧЕНИЕ] Подготовка датасета...",
            flush=True
        )

        self._check_dataset(self.train_dir)

        print(
            f"[ОБУЧЕНИЕ] Папка: {self.train_dir}",
            flush=True
        )

        val_ds = tf.keras.utils.image_dataset_from_directory(
            self.train_dir,
            labels="inferred",
            label_mode="int",
            class_names=list(CLASS_NAMES),
            color_mode="grayscale",
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            validation_split=VALIDATION_SPLIT,
            subset="validation",
            seed=RANDOM_SEED,
            shuffle=True
        )

        train_ds = tf.keras.utils.image_dataset_from_directory(
            self.train_dir,
            labels="inferred",
            label_mode="int",
            class_names=list(CLASS_NAMES),
            color_mode="grayscale",
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            validation_split=VALIDATION_SPLIT,
            subset="training",
            seed=RANDOM_SEED,
            shuffle=True
        )

        autotune = tf.data.AUTOTUNE

        train_ds = train_ds.prefetch(autotune)
        val_ds = val_ds.prefetch(autotune)

        labels = np.concatenate([
            batch_labels.numpy()
            for _, batch_labels in train_ds
        ])

        counts = np.bincount(
            labels,
            minlength=len(CLASS_NAMES)
        )

        if np.any(counts == 0):
            raise ValueError(
                "В обучающей выборке обнаружен пустой класс."
            )

        total = len(labels)

        class_weights = {
            index: float(
                total / (len(CLASS_NAMES) * count)
            )
            for index, count in enumerate(counts)
        }

        print(
            "[ОБУЧЕНИЕ] Количество изображений по классам:",
            dict(zip(CLASS_NAMES, counts.tolist())),
            flush=True
        )

        print(
            "[ОБУЧЕНИЕ] Доступные GPU:",
            tf.config.list_physical_devices("GPU"),
            flush=True
        )

        print(
            f"[ОБУЧЕНИЕ] Запуск на {EPOCHS} эпох "
            "(с ранней остановкой)...",
            flush=True
        )

        self.model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.model = self._build_model()
        self.model.summary()

        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(self.model_path),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                verbose=1
            ),

            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=8,
                restore_best_weights=True,
                verbose=1
            ),

            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=0.000001,
                verbose=1
            )
        ]

        history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )

        self.model.save(str(self.model_path))

        print(
            f"[ОБУЧЕНИЕ] Модель сохранена: {self.model_path}",
            flush=True
        )

        print(
            "[ОБУЧЕНИЕ] Лучшая точность на validation:",
            f"{max(history.history['val_accuracy']):.4f}",
            flush=True
        )

        return str(self.model_path)

    def load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Файл модели не найден: {self.model_path}\n"
                "Сначала обучите модель или выберите существующий файл."
            )

        self.model = tf.keras.models.load_model(
            str(self.model_path)
        )

        print(
            f"[МОДЕЛЬ] Загружена: {self.model_path}",
            flush=True
        )

        return self.model

    def _ensure_model(self):
        if self.model is None:
            self.load_model()

    def evaluate_test(self):
        self._ensure_model()

        print(
            "\n[ТЕСТИРОВАНИЕ] Загрузка тестовых данных...",
            flush=True
        )

        print(
            f"[ТЕСТИРОВАНИЕ] Папка: {self.test_dir}",
            flush=True
        )

        test_ds = self._load_directory(
            self.test_dir,
            shuffle=False
        ).prefetch(tf.data.AUTOTUNE)

        metrics = self.model.evaluate(
            test_ds,
            verbose=1,
            return_dict=True
        )

        y_true = np.concatenate([
            labels.numpy()
            for _, labels in test_ds
        ])

        probabilities = self.model.predict(
            test_ds,
            verbose=1
        )

        y_pred = np.argmax(
            probabilities,
            axis=1
        )

        print(
            "\n========== РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ ==========",
            flush=True
        )

        print(
            f"Потери (loss): {metrics['loss']:.4f}",
            flush=True
        )

        print(
            f"Точность (accuracy): {metrics['accuracy']:.4f}",
            flush=True
        )

        print(
            "\nОтчёт по классам:",
            flush=True
        )

        print(
            classification_report(
                y_true,
                y_pred,
                labels=list(range(len(CLASS_NAMES))),
                target_names=list(CLASS_NAMES),
                zero_division=0,
                digits=4
            ),
            flush=True
        )

        print(
            "Матрица ошибок "
            "(строки - правильный класс, столбцы - предсказанный):",
            flush=True
        )

        print(
            confusion_matrix(
                y_true,
                y_pred,
                labels=list(range(len(CLASS_NAMES)))
            ),
            flush=True
        )

        print(
            "=============================================\n",
            flush=True
        )

        return metrics

    def predict_image(self, image_path):
        self._ensure_model()

        with Image.open(image_path) as source:
            rgb = np.asarray(source.convert("RGB"))

        gray = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2GRAY
        )

        height, width = gray.shape

        if (width, height) == IMAGE_SIZE:
            face = gray

            note = (
                "Изображение 48×48 принято "
                "как готовый фрагмент лица."
            )

        else:
            detected_faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(40, 40)
            )

            if len(detected_faces) > 0:
                x, y, w, h = max(
                    detected_faces,
                    key=lambda item: item[2] * item[3]
                )

                margin_x = int(w * 0.15)
                margin_y = int(h * 0.15)

                x1 = max(0, x - margin_x)
                y1 = max(0, y - margin_y)

                x2 = min(width, x + w + margin_x)
                y2 = min(height, y + h + margin_y)

                face = gray[y1:y2, x1:x2]

                note = (
                    "Лицо обнаружено"
                )

            else:
                face = gray

                note = (
                    "Лицо не обнаружено: модель анализировала "
                    "всё изображение => результат может быть неточным."
                )

        face = cv2.resize(
            face,
            IMAGE_SIZE,
            interpolation=cv2.INTER_AREA
        )

        model_input = face.astype("float32")[
            np.newaxis, ..., np.newaxis
        ]

        probabilities = self.model.predict(
            model_input,
            verbose=0
        )[0]

        best_index = int(
            np.argmax(probabilities)
        )

        return (
            CLASS_NAMES[best_index],
            float(probabilities[best_index]),
            note
        )