#!/usr/bin/env python3
"""Generic web scraper powered by ScrapeGraphAI + OpenAI.

Usage:
    python scraper.py <url> "<what to extract>"

Example:
    python scraper.py https://example.com "Extract the page title and all links"

Requires OPENAI_API_KEY to be set in the environment (or a .env file).
"""

import argparse
import json
import os
import sys

from dotenv import load_dotenv
from scrapegraphai.graphs import SmartScraperGraph


def build_config(model: str) -> dict:
    return {
        "llm": {
            "api_key": os.environ["OPENAI_API_KEY"],
            "model": f"openai/{model}",
        },
        "verbose": False,
        "headless": True,
    }


def scrape(url: str, prompt: str, model: str) -> dict:
    graph = SmartScraperGraph(prompt=prompt, source=url, config=build_config(model))
    return graph.run()


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Scrape a URL with ScrapeGraphAI")
    parser.add_argument("url", help="URL of the page to scrape")
    parser.add_argument("prompt", help="Natural-language description of what to extract")
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="OpenAI model to use (default: gpt-4o-mini)",
    )
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is not set (env var or .env file).", file=sys.stderr)
        return 1

    result = scrape(args.url, args.prompt, args.model)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
