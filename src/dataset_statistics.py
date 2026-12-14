"""Basic statistics about the Inspec dataset, used for the EDA.
Before implementing the methods, the length of the abstracts needs to be known, how many keyphrases each abstract has,
how long the keyphrases are and how many actually appear in the text because only those can be found by extractive methods."""

PUNCTUATION_TO_REMOVE = ",.:;()[]{}\"'?!"

def count_words(text: str) -> int:
    """Return the number of words in a text."""
    return len(text.split())

def normalize_for_matching(text: str) -> str:
    """Lowercase the text, replace punctuation with spaces and remove extra spaces,
    so that a word like "tissues." in the text matches the keyphrase "tissues" """
    text = text.lower()
    for character in PUNCTUATION_TO_REMOVE:
        text = text.replace(character, " ")
    return " ".join(text.split())

def is_phrase_in_text(phrase: str, text: str) -> bool:
    """Check if a phrase appears in the text as whole words.
    Because adding a space before and after both strings make sure only whole words are matched only.
    For example: keyphrase "u" (uranium) must not match the letter "u" inside the word "used". """
    phrase = normalize_for_matching(phrase)
    text = normalize_for_matching(text)
    return(" " + phrase + " ") in (" " + text + " ")

def get_all_gold_keyphrases(document: dict) -> list[str]:
    """Return all gold keyphrases of a document (present + absent fields together).
    Because the extractive / abstractive split of midas/inspec is not totally reliable 
    (e.g. "biological tissues" is marked absent but appears in the text), so the full list is checked. """
    return document["keyphrases"] + document["absent_keyphrases"]

def compute_text_length_statistics(documents: list[dict]) -> dict:
    """Return minimum, maximum and avg number of words per document."""
    lengths = []
    for document in documents:
        lengths.append(count_words(document["text"]))

    return {
        "min_words": min(lengths),
        "max_words": max(lengths),
        "average_words": round(sum(lengths) / len(lengths), 1),
    } 

def compute_keyphrase_statistics(documents: list[dict]) -> dict:
    """Return statistics about the gold keyphrases:
    - average number of keyphrases per document
    - how many keyphrases have 1, 2, 3 or 4+ words
    - percentage of keyphrases that appear in the text
    - how many keyphrases form the "absent" field actually appear in the text"""
    total_keyphrases = 0
    present_keyphrases = 0
    wrongly_marked_absent = 0
    length_counts = {"1 word": 0, "2 words": 0, "3 words": 0, "4+ words": 0}

    for document in documents:
        text = document["text"]

        for phrase in get_all_gold_keyphrases(document):
            total_keyphrases += 1

            if is_phrase_in_text(phrase, text):
                present_keyphrases += 1

            number_of_words = count_words(phrase)
            if number_of_words == 1:
                length_counts["1 word"] += 1
            elif number_of_words == 2:
                length_counts["2 words"] += 1
            elif number_of_words == 3:
                length_counts["3 words"] += 1
            else:
                length_counts["4+ words"] += 1

        # Count dataset errors seen in the EDA
        for phrase in document["absent_keyphrases"]:
            if is_phrase_in_text(phrase, text):
                wrongly_marked_absent += 1   

    return {
        "average_per_document": round(total_keyphrases / len(documents), 1),
        "length_counts": length_counts,
        "percent_present_in_text": round(100 * present_keyphrases / total_keyphrases, 1),
        "absent_field_but_in_text": wrongly_marked_absent,
    }

if __name__ == "__main__":
    from data_loading import load_inspec_split

    for split_name in ["train", "validation", "test"]:
        documents = load_inspec_split(split_name)
        print("\n=== " + split_name + " (" + str(len(documents)) + " documents) ===")
        print("Text length:", compute_text_length_statistics(documents))
        print("Keyphrases:", compute_keyphrase_statistics(documents))