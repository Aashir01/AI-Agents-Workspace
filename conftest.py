import os

# Tests are deterministic and offline even when an API key is configured.
os.environ["AGENTKIT_LLM"] = "mock"
# Tests must not write into a developer's shared ops DB or ship spans to a collector.
for _var in ("AGENTKIT_OPS_DB", "OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
             "AGENTKIT_API_KEYS"):
    os.environ.pop(_var, None)
