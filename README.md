In this project, you are going to make a chatbot to scrape LLM Inference Serving websites to research costs of serving various LLMs. You will do this by writing an MCP Server that hooks up to Firecrawl's API and saving the data in a SQLite Database. You should use the following websites to scrape:

- "cloudrift": "https://www.cloudrift.ai/inference"
- "deepinfra": "https://deepinfra.com/pricing"
- "fireworks": "https://fireworks.ai/pricing#serverless-pricing"
- "groq": "https://groq.com/pricing"

1. Make a venv with uv
2. Sync venv with pyproject.toml (`uv sync`)
3. Make an API Key on Anthropic and Firecrawl
4. Complete the 2 tool calls in `starter_server.py`
5. Change the `server_config.json` to point to your server file
6. Complete any section in `starter_client.py` that has "#complete".
7. Test using any methods taught in the course
8. Use the following prompts in your chatbot but play around with all the LLM providers in the list above: 
    - "How much does cloudrift ai (https://www.cloudrift.ai/inference) charge for deepseek v3?"
    - "How much does deepinfra (https://deepinfra.com/pricing) charge for deepseek v3"
    - "Compare cloudrift ai and deepinfra's costs for deepseek v3"


To complete the project, your scraper server needs to talk to the Firecrawl service. This requires a free API key.

Go to the Sign-up Page Use this link to create a new, free account: (opens in a new tab)https://www.firecrawl.dev/signin(opens in a new tab) You can sign up quickly using a Google, GitHub, or email account.
Find Your API Key Once you have signed in, you will be on your dashboard.
On the left-hand menu, click on the "API Keys" section.
You will see your first API key already created for you, labeled "Default".
Copy Your Key Copy the API key (it will be a long string that starts with fc-...).
Add the Key to Your Project Open the .env file in your project folder. Paste your Firecrawl API key directly after FIRECRAWL_API_KEY=. Your .env file should look like this (but with your real keys):
FIRECRAWL_API_KEY=fc-your-firecrawl-key-goes-here
That's it! Once your key is in the .env file, your starter_server.py will be able to connect to Firecrawl and scrape the websites.



```

python - <<'PY'
import os
import zipfile

root = os.getcwd()
output = os.path.join(root, "PriceScout_submission.zip")

with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
    for folder, dirs, files in os.walk(root):
        dirs[:] = [
            d for d in dirs
            if d not in {".venv", "venv", "__pycache__", ".git"}
        ]
        for filename in files:
            path = os.path.join(folder, filename)
            relative = os.path.relpath(path, root)

            if filename == ".env" or filename.endswith(".pyc"):
                continue
            if relative == "PriceScout_submission.zip":
                continue

            z.write(path, relative)

print(f"Created: {output}")
print(f"Size: {os.path.getsize(output):,} bytes")
PY
```