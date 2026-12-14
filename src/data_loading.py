"""Load the Inspec dataset and convert it to plain text + gold keyphrases.
Source: Hugging Face datasets docs (loading JSON files) and the
midas/inspec dataset card on the Hugging Face hub."""

from datasets import load_dataset

# the midas/inspe repo uses a loading script, which recent version of
# 'datasets' no longer support, so its raw .jsonl files are loaded directly
INSPEC_FILES = {
    "train": "hf://datasets/midas/inspec/train.jsonl",
    "validation": "hf://datasets/midas/inspec/valid.jsonl",
    "test": "hf://datasets/midas/inspec/test.jsonl",
}

# The documents were tokenized with some form of convention, so brackets are written from the special codes
# So the text looks like a normal abstract
BRACKET_TOKENS = {
    "-LRB-": "(",
    "-RRB-": ")",
    "-LSB-": "[",
    "-RSB-": "]",
    "-LCB-": "{",
    "-RCB-": "}",
}

def load_inspec_raw():
    """Download Inspec and return the three splits (train, val, test) as a DatasetDict."""
    return load_dataset("json", data_files=INSPEC_FILES)

def tokens_to_text(tokens: list[str]) -> str:
    """Join a list of tokens back into a readable text."""

    words = []
    for token in tokens:
        # Replace bracket codes
        words.append(BRACKET_TOKENS.get(token, token))

    text = " ".join(words)

    # Remove extra spaces around punctuation and brackets
    text = text.replace(" ,", ",").replace(" .", ".")
    text = text.replace(" :", ":").replace(" ;", ";")
    text = text.replace("( ", "(").replace(" )", ")")
    return text

def convert_example(example: dict) -> dict:
    """Turn one raw Inspec example into the format used in the project.
    
    - text: title + abstract as one string
    - keyphrases: gold keyphrases that appear in the text (used for eval)
    - absent_keyphrases: gold keyphrases that do not appear in the text (used for recall ceiling)"""
    return {
        "id": example["paper_id"],
        "text": tokens_to_text(example["document"]),
        "keyphrases": example["extractive_keyphrases"],
        "absent_keyphrases": example["abstractive_keyphrases"],
    }

def load_inspec_split(split_name: str) -> list[dict]:
    """Load one split as a list of documents."""
    raw_data = load_inspec_raw()

    documents = []
    for example in raw_data[split_name]:
        documents.append(convert_example(example))
    return documents

if __name__ == "__main__":
    test_documents = load_inspec_split("test")
    print("Number of test documents:", len(test_documents))

    first_document = test_documents[0]
    print("\nText (first 300 characters):")
    print(first_document["text"][:300])
    print("\nFirst 5 gold keyphrases:", first_document["keyphrases"][:5])
    print("Absent keyphrases:", first_document["absent_keyphrases"])