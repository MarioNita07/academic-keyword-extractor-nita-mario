"""Evaluation of keyphrase extraction methods on Inspec.
Metrics: Precision@k, Recall@k and F1@k, computed for each document and averaged over all documents."""

import time

from nltk.stem import PorterStemmer

from dataset_statistics import normalize_for_matching, get_all_gold_keyphrases

# about 10 gold keyphrases per doc
K_VALUES = [5, 10]

stemmer = PorterStemmer()

def normalize_phrase(phrase: str) -> str:
    """Lowercase a phrase, remove punctuation and stem every word.
    Because predicted and gold keyphrases are compared after stemming, so small differences
    such as singular / plural are not counted as errors."""
    words = normalize_for_matching(phrase).split()

    stemmed_words = []
    for word in words:
        stemmed_words.append(stemmer.stem(word))
    return " ".join(stemmed_words)

def normalize_and_remove_duplicates(phrases: list[str]) -> list[str]:
    """Normalize phrases and keep only the first occurence of each one in order.
    Because "neural network" and "neural networks" become the same phrase after stemming."""

    unique_phrases = []
    for phrase in phrases:
        normalized = normalize_phrase(phrase)
        if normalized not in unique_phrases:
            unique_phrases.append(normalized)
    return unique_phrases

def evaluate_document(predicted_phrases: list[str], gold_phrases: list[str], k: int) -> dict:
    """Compute precision@k, recall@k and f1@k for one document.
    Precision is divided by the predictions kept and not always by k because a method that returns 
    fewer than k phrases is not penalized for phrases it could not produce."""
    predictions = normalize_and_remove_duplicates(predicted_phrases)[:k]
    gold = normalize_and_remove_duplicates(gold_phrases)

    correct = 0
    for phrase in predictions:
        if phrase in gold:
            correct += 1

    if len(predictions) > 0:
        precision = correct / len(predictions)
    else:
        precision = 0.0

    if len(gold) > 0:
        recall = correct / len(gold)
    else:
        recall = 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {"precision": precision, "recall": recall, "f1": f1}

def evaluate_method(extract_function, documents: list[dict], k_values: list[int] = K_VALUES) -> dict:
    """Run one extraction method on all docs and average the metrics.
    extract_function(text, k) must return a list of (phrase, score) pairs.
    Returns a dictionary such as {"P@5": ..., "R@5": ..., "F1@5": ...,
    "P@10": ..., ..., "seconds_per_document": ...}.

    Because the method is called once with the largest k; the smaller k values
    use the first predictions of the same list, so each method runs only once."""
    max_k = max(k_values)

    totals = {}
    for k in k_values:
        totals["P@" + str(k)] = 0.0
        totals["R@" + str(k)] = 0.0
        totals["F1@" + str(k)] = 0.0
    total_time = 0.0

    for document in documents:
        start_time = time.perf_counter()
        results = extract_function(document["text"], max_k)
        total_time += time.perf_counter() - start_time

        predicted_phrases = []
        for phrase, score in results:
            predicted_phrases.append(phrase)
        gold_phrases = get_all_gold_keyphrases(document)

        for k in k_values:
            scores = evaluate_document(predicted_phrases, gold_phrases, k)
            totals["P@" + str(k)] += scores["precision"]
            totals["R@" + str(k)] += scores["recall"]
            totals["F1@" + str(k)] += scores["f1"]

    averages = {}
    for metric_name in totals:
        averages[metric_name] = round(totals[metric_name] / len(documents), 4)
    averages["seconds_per_document"] = round(total_time / len(documents), 4)
    return averages

def compute_recall_ceiling(documents: list[dict]) -> float:
    """Percentage of gold keyphrases that appear in the text after stemming.
    Becasue extractive methods can only return phrases taken from the text,
    so no method can reach a higher recall than this value."""
    found_keyphrases = 0
    total_keyphrases = 0

    for document in documents:
        stemmed_text = " " + normalize_phrase(document["text"]) + " "
        gold = normalize_and_remove_duplicates(get_all_gold_keyphrases(document))

        for phrase in gold:
            total_keyphrases += 1
            if (" " + phrase + " ") in stemmed_text:
                found_keyphrases += 1

    return round(100 * found_keyphrases / total_keyphrases, 1)

# check of the metrics on a small example and on the test set.
if __name__ == "__main__":
    from data_loading import load_inspec_split

    print(normalize_phrase("Neural Networks"))   # expected: neural network

    # 3 predictions, 2 gold keyphrases, 1 correct match ("neural networks")
    # expected precision 1/3 = 0.33, recall 1/2 = 0.5, F1 = 0.4
    example_scores = evaluate_document(
        ["neural networks", "graph", "deep learning"],
        ["neural network", "deep learning models"],
        k=3,
    )
    print(example_scores)

    test_documents = load_inspec_split("test")
    print("Recall ceiling (test, with stemming):",
          compute_recall_ceiling(test_documents), "%")