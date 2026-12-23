"""Настройки kedro-проекта"""

import os

from kedro.config import OmegaConfigLoader
from omegaconf import OmegaConf


class ASRConfigLoader(OmegaConfigLoader):
    def __getitem__(self, key):
        if key == "catalog":
            # Каталог загружается отдельно от parameters. Учитываем и файлы окружения, и --params.
            paths = self["parameters"]["paths"]
            OmegaConf.register_resolver("asr_path", lambda name: paths[name], replace=True)
        config = super().__getitem__(key)
        if key == "parameters":
            # Выбираем скорость после объединения base, окружения и --params.
            optimizer = config["training"]["optimizer"]
            rates = optimizer["learning_rate"]
            if isinstance(rates, dict):
                enabled = config["model"]["lora"]["enabled"]
                optimizer["learning_rate"] = rates["lora" if enabled else "full"]
        return config


CONFIG_LOADER_CLASS = ASRConfigLoader
CONFIG_LOADER_ARGS = {
    "base_env": "base",
    "default_run_env": "local",
    "config_patterns": {
        "parameters": [
            "parameters*",
            "parameters*/**",
            "source*",
            "text*",
        ],
    },
    "merge_strategy": {"parameters": "soft"},
    "custom_resolvers": {
        "runenv": lambda name, default=None: os.environ.get(name, default),
    },
}
