import os

from dotenv import load_dotenv
from groq import Groq


def main():
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing.")

    client = Groq(api_key=api_key)

    models = client.models.list()

    print("=" * 60)
    print("Available Groq Models")
    print("=" * 60)

    for model in sorted(models.data, key=lambda m: m.id):
        print(model.id)


if __name__ == "__main__":
    main()