from datasets import load_dataset


def load_go_emotions(
    split="train",
    limit=100
):

    if limit <= 0:
        raise ValueError("limit must be greater than zero")

    dataset = load_dataset(
        "google-research-datasets/go_emotions",
        split=f"{split}[:{limit}]"
    )

    texts = dataset["text"]

    return texts
