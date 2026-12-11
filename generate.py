import json
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/generate"


def load_config(path="config.json"):
    """Load model and sampling parameters from the JSON config file."""
    with open(path, "r") as f:
        return json.load(f)


def generate_message(config):
    """Send one generation request to the local Ollama model and return its text."""
    payload = {
        "model": config["model"],
        "prompt": config["prompt"],
        "stream": False,
        "think": False,
        "options": {
            "temperature": config["temperature"],
            "top_k": config["top_k"],
            "top_p": config["top_p"],
            "repeat_penalty": config["repeat_penalty"],
            "num_predict": config["num_predict"],
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["response"].strip()


def main():
    """Run the prompt multiple times and summarize response uniqueness."""
    config = load_config()
    print(f"Model: {config['model']}")
    print(
        f"Settings -> temperature={config['temperature']}, "
        f"top_k={config['top_k']}, top_p={config['top_p']}, "
        f"repeat_penalty={config['repeat_penalty']}\n"
    )

    messages = []
    for i in range(1, config["runs"] + 1):
        message = generate_message(config)
        messages.append(message)
        print(f"[{i}] {message}\n")

    unique_count = len(set(messages))
    print(f"Unique outputs: {unique_count}/{len(messages)}")


if __name__ == "__main__":
    main()
