"""Interactive text chat through the gateway. Requires `pip install openai`."""

import argparse
import os

from openai import OpenAI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    history = [{"role": "system", "content": "You are a helpful assistant. Answer clearly and concisely."}]
    with OpenAI(base_url=args.base_url, api_key=os.environ.get("PDSERVE_API_KEY", "local"),
                max_retries=0) as client:
        while True:
            try:
                message = input("You: ")
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not message.strip():
                continue
            messages = history + [{"role": "user", "content": message}]
            answer = []
            print("Assistant: ", end="", flush=True)
            with client.chat.completions.create(model=args.model, messages=messages, stream=True,
                                                 max_completion_tokens=args.max_tokens) as stream:
                for chunk in stream:
                    if chunk.choices:
                        content = chunk.choices[0].delta.content or ""
                        answer.append(content)
                        print(content, end="", flush=True)
            print()
            history = messages + [{"role": "assistant", "content": "".join(answer)}]


if __name__ == "__main__":
    main()
