import yaml
from typing import Literal 
def pick_model(
        provider: Literal["openai", "google", "groq"],
        technique:str,
        config_path: str = "config/models.yaml",
)-> str:
    """Pick the model based on the provider and technique."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if provider not in config:
        raise ValueError(f"Provider '{provider}' not found in config")

    provider_config = config[provider]
    if technique not in provider_config:
        raise ValueError(f"Technique '{technique}' not found for provider '{provider}' in config")

    return provider_config[technique]