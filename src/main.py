import config  # noqa: F401 - importing config initializes the API client
from classifier import EmotionClassifier
from dataset_loader import load_go_emotions


def run_dataset_demo():

    print(
        "\nLoading GoEmotions dataset...\n"
    )

    texts = load_go_emotions(
        limit=10
    )

    classifier = EmotionClassifier()

    for index, text in enumerate(
        texts,
        start=1
    ):

        prediction = classifier.predict(
            text
        )

        print(
            f"\nExample {index}"
        )

        print(
            f"Text: {text}"
        )

        print(
            f"Predictions: {prediction}"
        )

        print(
            "-" * 60
        )


def run_interactive_mode():

    classifier = EmotionClassifier()

    print(
        "\nMulti-Label Emotion Classifier"
    )

    print(
        "Type 'quit' to exit.\n"
    )

    while True:

        text = input(
            "Enter text: "
        ).strip()

        if text.casefold() == "quit":
            break

        if not text:
            print("\nPlease enter some text.\n")
            continue

        prediction = (
            classifier.predict(
                text
            )
        )

        print(
            "\nPredicted emotions:"
        )

        print(
            prediction
        )

        print()


def main():

    print(
        "\n1. Dataset Demo"
    )

    print(
        "2. Interactive Mode"
    )

    try:
        choice = input(
            "\nChoose option: "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting.")
        return

    if choice == "1":
        run_dataset_demo()

    elif choice == "2":
        run_interactive_mode()

    else:
        print(
            "Invalid option."
        )


if __name__ == "__main__":
    main()
