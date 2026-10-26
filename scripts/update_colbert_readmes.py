import argparse
from pathlib import Path
from huggingface_hub import HfApi

CONFIGS = [
    {
        "repo_id": "VictorMorand/Colbert-ettin-68m-mxbread-pearson",
        "short_name": "Colbert-ettin-68m-mxbread-pearson",
        "base": "cross-encoder/ettin-reranker-68m-v1",
        "total_parameters": "68,144,640 (68.14M)",
    },
    {
        "repo_id": "VictorMorand/Colbert-ettin-150m-mxbread-pearson",
        "short_name": "Colbert-ettin-150m-mxbread-pearson",
        "base": "cross-encoder/ettin-reranker-150m-v1",
        "total_parameters": "150,000,000 (150M)",
    },
    {
        "repo_id": "VictorMorand/Colbert-ettin-400m-mxbread-pearson",
        "short_name": "Colbert-ettin-400m-mxbread-pearson",
        "base": "cross-encoder/ettin-reranker-400m-v1",
        "total_parameters": "400,000,000 (400M)",
    },
]


def render_card(template: str, cfg: dict) -> str:
    rendered = template
    rendered = rendered.replace("{{base}}", cfg["base"])
    rendered = rendered.replace("{{model_id}}", cfg["repo_id"])
    rendered = rendered.replace("{{short_name}}", cfg["short_name"])
    rendered = rendered.replace("{{total_parameters}}", cfg["total_parameters"])
    return rendered


def main():
    parser = argparse.ArgumentParser(description="Update ColBERT model cards on Hugging Face Hub.")
    parser.add_argument(
        "--repo-id",
        type=str,
        default="VictorMorand/Colbert-ettin-68m-mxbread-pearson",
        help="Specific repository ID to update (default: VictorMorand/Colbert-ettin-68m-mxbread-pearson). Pass 'all' for all configured repos.",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Upload the rendered card directly to the Hugging Face Hub (default is dry-run mode).",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=Path("src/cross_encoders_training/ColbertCard.md"),
        help="Path to ColbertCard.md template",
    )
    args = parser.parse_args()

    template = args.template.read_text(encoding="utf-8")
    targets = (
        CONFIGS if args.repo_id.lower() == "all" else [c for c in CONFIGS if c["repo_id"] == args.repo_id]
    )

    if not targets:
        raise ValueError(f"No configuration found matching --repo-id='{args.repo_id}'")

    api = HfApi() if args.push else None

    for cfg in targets:
        rendered = render_card(template, cfg)
        repo = cfg["repo_id"]
        print(f"\n{'='*70}\n[Model: {repo}]")
        print(f"Rendered size: {len(rendered)} bytes")

        if args.push:
            print(f"Uploading new README.md to {repo}...")
            api.upload_file(
                path_or_fileobj=rendered.encode("utf-8"),
                path_in_repo="README.md",
                repo_id=repo,
                commit_message="docs: update model card with Pearson distillation training details and metadata",
            )
            print(f"Successfully updated {repo}!")
        else:
            print("(Dry run: previewing first 60 lines of rendered card)")
            print("\n".join(rendered.splitlines()[:60]))
            print("...\n[Pass --push to upload to Hugging Face Hub]")


if __name__ == "__main__":
    main()
