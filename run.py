import os

from dotenv import load_dotenv

from agents.brick_calculator import create_brick_calculator_agent


def main() -> None:
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    load_dotenv(env_path)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("Error: HF_TOKEN environment variable not set")
        return

    agent = create_brick_calculator_agent(api_key=hf_token)

    response = agent(
        "Calculate how many bricks I need for a house that is "
        "40 feet long, 30 feet wide, 10 feet tall, with 6 windows and 2 doors."
    )

    print("Response:", response)


if __name__ == "__main__":
    main()
