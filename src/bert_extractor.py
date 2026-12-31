"""DistilBERT fine-tuned on Inspec for keyphrase extraction (B / I / O labels).
The model is trained on Kaggle (notebooks/03_bert_finetuning_kaggle.ipynb)
and loaded here from the models/distilbert-inspec/ folder."""

import os

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from preprocessing import clean_text, nlp

# Path built from the location of this file, so it works from any working folder
MODEL_FOLDER = os.path.join(os.path.dirname(__file__), "..", "models", "distilbert-inspec")

LABELS = ["O", "B", "I"]

if not os.path.isdir(MODEL_FOLDER):
    raise FileNotFoundError(
        "Fine-tuned model not found in " + MODEL_FOLDER + ". Download distilbert-inspec.zip from "
        "https://github.com/MarioNita07/academic-keyword-extractor-nita-mario/releases "
        "and unzip it into models/distilbert-inspec/"
    )

tokenizer = AutoTokenizer.from_pretrained(MODEL_FOLDER)
model = AutoModelForTokenClassification.from_pretrained(MODEL_FOLDER)
model.eval() # prediction mode

def get_word_labels(words: list[str]) -> tuple[dict, dict]:
    """Return the predicted label (O / B / I) and the model confidence for every word.
    Each word gets the label of its first sub-word, as during training."""
    encoded = tokenizer(
        words, is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt"
    )
    with torch.no_grad():
        logits = model(**encoded).logits[0]
    probabilities = torch.softmax(logits, dim=-1).numpy()

    labels = {}
    confidences = {}
    for token_index, word_id in enumerate(encoded.word_ids()):
        if word_id is None or word_id in labels:
            continue
        label_id = int(np.argmax(probabilities[token_index]))
        labels[word_id] = LABELS[label_id]
        confidences[word_id] = float(probabilities[token_index][label_id])
    return labels, confidences

def save_phrase(keyphrases: dict, phrase: str, confidences: list[float]):
    """Store a phrase with its average confidence (the best score if it appears twice)."""
    phrase = phrase.lower()
    score = sum(confidences) / len(confidences)
    if phrase not in keyphrases or score > keyphrases[phrase]:
        keyphrases[phrase] = score


def extract_keyphrases_bert(text: str, k: int = 10) -> list[tuple[str, float]]:
    """Return up to k keyphrases found by the fine-tuned model

    B starts a keyphrase, I continues it, O ends it. An I without a B before it
    also starts a keyphrase, because the model can sometimes miss the B.
    """
    # Only the spaCy tokenizer is used here, because only the words are needed; it also separates punctuation, like in Inspec.
    doc = nlp.tokenizer(clean_text(text))
    words = []
    for token in doc:
        words.append(token.text)
    if len(words) == 0:
        return []

    labels, confidences = get_word_labels(words)

    keyphrases = {}
    phrase_start = None
    phrase_confidences = []

    for word_id in range(len(words)):
        label = labels.get(word_id, "O")   # words cut off by the 512 limit count as O

        if label == "I" and phrase_start is not None:
            phrase_confidences.append(confidences[word_id])
            continue

        # Any other label ends the current phrase.
        if phrase_start is not None:
            # doc[start:end].text keeps the original spacing
            save_phrase(keyphrases, doc[phrase_start:word_id].text, phrase_confidences)
            phrase_start = None
            phrase_confidences = []

        if label != "O": 
            phrase_start = word_id
            phrase_confidences = [confidences[word_id]]

    if phrase_start is not None:
        save_phrase(keyphrases, doc[phrase_start:].text, phrase_confidences)

    ranked = sorted(keyphrases.items(), key=lambda pair: pair[1], reverse=True)
    return ranked[:k]


# check: keyphrases for one abstract, then evaluation on the test split.
if __name__ == "__main__":
    from data_loading import load_inspec_split
    from evaluation import evaluate_method

    test_documents = load_inspec_split("test")

    print("Top 10 BERT keyphrases for the first test abstract:")
    for phrase, score in extract_keyphrases_bert(test_documents[0]["text"], k=10):
        print(round(score, 3), phrase)

    print("\nEvaluation on the test split (500 abstracts):")
    print(evaluate_method(extract_keyphrases_bert, test_documents))