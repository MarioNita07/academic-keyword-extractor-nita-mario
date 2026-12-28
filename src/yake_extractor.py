"""YAKE: Yet Another Keyword Extractor
Each word gets a score from statistical features of the document: casing,
position in the text, frequency, how many different words surround it and
in how many sentences it appears. Phrase scores combine their word scores.
In YAKE a lower score means a more important phrase.
Like RAKE it needs no corpus and no training, but it uses more features"""

import yake

from preprocessing import clean_text


def extract_keyphrases_yake(text: str, k: int = 10) -> list[tuple[str, float]]:
    """Return the k best YAKE phrases, ordered from best to worst.

    n=3 because about 91% of the Inspec keyphrases have 1-3 words.
    dedupLim=0.9 (library default) because very similar phrases are removed,
    so the same concept does not take several places in the top k.
    """
    extractor = yake.KeywordExtractor(lan="en", n=3, top=k, dedupLim=0.9)
    # yake already returns (phrase, score) pairs, ordered from best to worst.
    return list(extractor.extract_keywords(clean_text(text)))

# check: keyphrases for one abstract, then evaluation on the test split.
if __name__ == "__main__":
    from data_loading import load_inspec_split
    from evaluation import evaluate_method

    test_documents = load_inspec_split("test")

    print("Top 10 YAKE keyphrases for the first test abstract (lower score = better):")
    for phrase, score in extract_keyphrases_yake(test_documents[0]["text"], k=10):
        print(round(score, 4), phrase)

    print("\nEvaluation on the test split (500 abstracts):")
    print(evaluate_method(extract_keyphrases_yake, test_documents))