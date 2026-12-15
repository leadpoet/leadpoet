"""Per-run spending limits shared by campaign previews and the publication scheduler."""

# Per-run ceilings include the next call reservation while earlier charges remain spent.
RECOMMENDED_CAPS_MICROUSD = {
    "qwen/qwen3.8-27b": 45_000,
    "deepseek/deepseek-v4.1-flash-1017": 25_000,
    "nvidia/nemotron-3.5-super-vl": 25_000,
    "deepseek/deepseek-v4-pro-0813": 100_000,
    "moonshotai/kimi-k3.1-pro": 180_000,
    "mistralai/mistral-large-4-0": 65_000,
    "thinkingmachines/inkling-2-mini": 15_000,
}
