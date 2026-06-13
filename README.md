# Multi-Label Sentiment Classifier

A zero-shot emotion classification project using:

- scikit-LLM
- Groq
- Llama 3.3 70B
- Hugging Face Datasets

## Features

- Multi-label classification
- Zero-shot inference
- No training required
- GoEmotions dataset support
- Interactive CLI mode

## Installation

```bash
git clone https://github.com/yourusername/multi-label-sentiment-classifier.git

cd multi-label-sentiment-classifier

uv sync
```

## Setup

Create a .env file:

```env
GROQ_API_KEY=your_api_key_here
```

## Run

```bash
uv run python src/main.py
```

## Example

Input:

```text
I absolutely love the battery life but hate the design.
```

Output:

```text
['joy', 'admiration', 'disappointment']
```

## Dataset

GoEmotions Dataset from Hugging Face.

## Future Improvements

- Streamlit Dashboard
- FastAPI API
- Docker Support
- CSV Batch Processing
- Evaluation Metrics
