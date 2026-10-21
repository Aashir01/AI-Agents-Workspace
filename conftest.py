import os

# Tests are deterministic and offline even when an API key is configured.
os.environ["AGENTKIT_LLM"] = "mock"
