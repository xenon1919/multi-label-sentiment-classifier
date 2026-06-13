from skllm.models.gpt.classification.zero_shot import (
    MultiLabelZeroShotGPTClassifier
)

EMOTION_LABELS = [
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "curiosity",
    "disappointment",
    "joy",
    "sadness",
    "surprise"
]


class EmotionClassifier:

    def __init__(self):

        self.classifier = (
            MultiLabelZeroShotGPTClassifier(
                model="custom_url::llama-3.3-70b-versatile",
                max_labels=3
            )
        )

        self.classifier.fit(
            None,
            [EMOTION_LABELS]
        )

    def predict(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        prediction = self.classifier.predict(
            [text.strip()]
        )

        return prediction[0]

    def predict_batch(self, texts):

        if not texts:
            return []

        predictions = self.classifier.predict(
            texts
        )

        return predictions
