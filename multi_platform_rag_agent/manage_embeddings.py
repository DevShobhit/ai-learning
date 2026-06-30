import argparse
import sys

from dotenv import load_dotenv

from embeddings_generators_and_retrievers import generate_embeddings

load_dotenv()


def main():
    parser = argparse.ArgumentParser(
        description="Generate embeddings for a specific company."
    )
    parser.add_argument(
        "-c",
        "--company",
        type=str,
        required=True,
        help="Name of the company (case-insensitive)",
    )
    parser.add_argument(
        "-p",
        "--provider",
        type=str,
        default="huggingface",
        choices=["huggingface", "openrouter", "google"],
        help="Embeddings provider to use (huggingface, openrouter, or google)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration of embeddings if they already exist",
    )

    args = parser.parse_args()

    try:
        generate_embeddings(args.company, provider=args.provider, force=args.force)
    except FileExistsError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
