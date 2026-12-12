"""CLI:  python -m app ask "question" [--doc note_001_diabetes_ckd] [--prompt v1]   |   python -m app chunks"""
import argparse, json
from .service import Service


def main():
    ap = argparse.ArgumentParser(prog="app")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("query")
    a.add_argument("--doc", help="restrict patient notes to one document")
    a.add_argument("--prompt", default="v3")
    sub.add_parser("chunks")
    args = ap.parse_args()
    if args.cmd == "chunks":
        for c in Service(use_embeddings=False).chunks:
            print(c.chunk_id, "|", c.section, "|", len(c.text.split()), "words")
        return
    print(json.dumps(Service(prompt_version=args.prompt).ask(args.query, args.doc).model_dump(), indent=2))


if __name__ == "__main__":
    main()
