class EmotionTranslator:
    def __init__(self):
        self.translations = {
            "angry": "Злость",
            "disgust": "Отвращение",
            "fear": "Страх",
            "happy": "Счастье",
            "neutral": "Нейтральное состояние",
            "sad": "Грусть",
            "surprise": "Удивление"
        }

    def to_russian(self, emotion: str) -> str:
        return self.translations.get(
            emotion,
            "Неизвестная эмоция"
        )