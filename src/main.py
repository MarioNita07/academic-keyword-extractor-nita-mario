"""Command-line interface of the keyword extractor.

Examples (run from the project folder):
    python src/main.py extract --text "We propose a graph neural network for ..."
    python src/main.py extract --file abstract.txt --methods rake keybert_mmr --k 10
    python src/main.py evaluate --methods all --k 5 10"""

import argparse
import csv
import os

METHOD_NAMES = ["tfidf", "rake", "yake", "textrank", "keybert", "keybert_mmr", "bert"]

RESULTS_FILE = "results/evaluation_results.csv"

def get_extract_function(method_name: str):
    """Return the extraction function of a method.
    Imports are done here because some methods load large models."""
    if method_name == "tfidf":
        from tfidf_extractor import extract_keyphrases_tfidf
        return extract_keyphrases_tfidf
    if method_name == "rake":
        from rake_extractor import extract_keyphrases_rake
        return extract_keyphrases_rake
    if method_name == "yake":
        from yake_extractor import extract_keyphrases_yake
        return extract_keyphrases_yake
    if method_name == "textrank":
        from textrank_extractor import extract_keyphrases_textrank
        return extract_keyphrases_textrank
    if method_name == "keybert":
        from keybert_extractor import extract_keyphrases_keybert
        return extract_keyphrases_keybert
    if method_name == "keybert_mmr":
        from keybert_extractor import extract_keyphrases_keybert_mmr
        return extract_keyphrases_keybert_mmr
    if method_name == "bert":
        from bert_extractor import extract_keyphrases_bert
        return extract_keyphrases_bert
    raise ValueError ("Unknown method: " + method_name)

def get_method_list(method_arguments: list[str]) -> list[str]:
    """Turn the method argument(s) into a list of method names ("all" for every method)."""
    if "all" in method_arguments:
        return METHOD_NAMES
    return method_arguments

def read_input_text(args) -> str:
    """Return the abstract given with --text or read it from the file given with --file."""
    if args.file is not None:
        with open(args.file, "r", encoding="utf-8") as input_file:
            return input_file.read()
    return args.text

def run_extract(args):
    """Extract keyphrases from one abstract with the chosen methods and print them."""
    if args.file is not None and not os.path.exists(args.file):
        print("File not found: " + args.file)
        return

    text = read_input_text(args)
    if text.strip() == "":
        print("The input text is empty.")
        return

    for method_name in get_method_list(args.methods):
        extract_function = get_extract_function(method_name)
        keyphrases = extract_function(text, args.k)

        print("\n=== " + method_name + " ===")
        if method_name == "yake":
            print("(for YAKE a lower score means a better keyphrase)")

        position = 1
        for phrase, score in keyphrases:
            print(str(position) + ". " + phrase + " (score: " + str(round(score, 4)) + ")")
            position += 1

def save_results(all_results: list[dict]):
    """Save the evaluation results as a CSV rable in the results/ folder."""
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)

    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=list(all_results[0].keys()))
        writer.writeheader()
        writer.writerows(all_results)

    print("\nResults saved to " + RESULTS_FILE)

def run_evaluate(args):
    """Evaluate the chosen methods on the Inspec test split and save the results."""
    from data_loading import load_inspec_split
    from evaluation import evaluate_method, compute_recall_ceiling

    test_documents = load_inspec_split("test")
    print("Test documents:", len(test_documents))
    print("Recall ceiling (with stemming):", compute_recall_ceiling(test_documents), "%")

    all_results = []
    for method_name in get_method_list(args.methods):
        print("\nEvaluating " + method_name + " ...")
        scores = evaluate_method(get_extract_function(method_name), test_documents, args.k)
        print(scores)

        row = {"method": method_name}
        row.update(scores) # adds P,R,F1@k ... to the same row
        all_results.append(row)

    save_results(all_results)

def build_argument_parser() -> argparse.ArgumentParser:
    """Define the two commands (extract, evaluate) and their options."""
    parser = argparse.ArgumentParser(
        description="Extract keyphrases from research paper abstracts."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser("extract", help="extract keyphrases from one abstract")
    # Exactly one of --text / --file must be given
    input_group = extract_parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--text", help="the abstract, given directly as text")
    input_group.add_argument("--file", help="path to a .txt file that contains the abstract")
    extract_parser.add_argument(
        "--methods", nargs="+", choices=METHOD_NAMES + ["all"], default=["keybert_mmr"],
        help="one or more methods, or all (default: keybert_mmr, best one on Inspec)",
    )
    extract_parser.add_argument("--k", type=int, default=10, help="number of keyphrases (default: 10)")

    evaluate_parser = subparsers.add_parser("evaluate", help="evaluate methods on the Inspec test split")
    evaluate_parser.add_argument(
        "--methods", nargs="+", choices=METHOD_NAMES + ["all"], default=["all"],
        help="one or more methods, or all (default: all)",
    )
    evaluate_parser.add_argument(
        "--k", nargs="+", type=int, default=[5, 10], help="values of k (default: 5 10)"
    )
    return parser

def main():
    args = build_argument_parser().parse_args()
    if args.command == "extract":
        run_extract(args)
    else:
        run_evaluate(args)

if __name__ == "__main__":
    main()