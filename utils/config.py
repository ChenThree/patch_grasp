"""Configuration management utilities for PatchGrasp.

Supports YAML configuration files with command-line argument overrides.

Example:
    # Load from YAML
    config = Config.from_yaml('configs/detr.yaml')
    
    # Override with command-line args
    config.update_from_args(['--training.epochs=100', '--optimizer.lr=0.0005'])
    
    # Access values
    epochs = config.get('training.epochs')
    lr = config.get('optimizer.lr')
"""

import argparse
import logging
import os
from typing import Any, Dict, List, Optional, Union

import yaml


class Config:
    """Configuration manager with YAML support and CLI overrides.

    Args:
        config_dict: Optional dictionary to initialize from
    """

    def __init__(self, config_dict: Optional[Dict] = None):
        self._config = config_dict or {}

    @classmethod
    def from_yaml(cls, path: str) -> 'Config':
        """Load configuration from YAML file.

        Args:
            path: Path to YAML file

        Returns:
            Config instance
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f'Config file not found: {path}')

        with open(path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)

        logging.info(f'Loaded config from: {path}')
        return cls(config_dict)

    @classmethod
    def from_args(cls, argv: Optional[List[str]] = None) -> 'Config':
        """Parse command-line arguments and load config.

        Args:
            argv: Command-line arguments (defaults to sys.argv[1:])

        Returns:
            Config instance
        """
        parser = argparse.ArgumentParser(description='PatchGrasp Training')
        parser.add_argument(
            '--config', '-c',
            type=str,
            required=True,
            help='Path to YAML configuration file'
        )
        parser.add_argument(
            '--opts',
            nargs='*',
            default=[],
            help='Override config options (e.g., training.epochs=100)'
        )

        args, unknown = parser.parse_known_args(argv)

        # Load base config
        config = cls.from_yaml(args.config)

        # Apply overrides from --opts
        if args.opts:
            config.update_from_args(args.opts)

        # Apply unknown args (for backward compatibility)
        if unknown:
            config.update_from_args(unknown)

        return config

    def get(self, key: str, default: Any = None) -> Any:
        """Get value by key (supports dot notation).

        Args:
            key: Key in dot notation (e.g., 'training.epochs')
            default: Default value if key not found

        Returns:
            Value or default
        """
        keys = key.split('.')
        value = self._config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any) -> None:
        """Set value by key (supports dot notation).

        Args:
            key: Key in dot notation (e.g., 'training.epochs')
            value: Value to set
        """
        keys = key.split('.')
        config = self._config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def update(self, other: Union[Dict, 'Config']) -> None:
        """Update config with another dict or Config.

        Args:
            other: Dictionary or Config to merge
        """
        if isinstance(other, Config):
            other = other._config
        self._deep_update(self._config, other)

    def update_from_args(self, args: List[str]) -> None:
        """Update config from command-line style arguments.

        Supports formats:
            - --key=value
            - --key value
            - key=value

        Args:
            args: List of argument strings
        """
        i = 0
        while i < len(args):
            arg = args[i]

            # Remove leading dashes
            if arg.startswith('--'):
                arg = arg[2:]
            elif arg.startswith('-'):
                arg = arg[1:]

            # Check for = in argument
            if '=' in arg:
                key, value = arg.split('=', 1)
            elif i + 1 < len(args):
                # Next argument is the value
                key = arg
                value = args[i + 1]
                i += 1
            else:
                # No value provided
                i += 1
                continue

            # Convert value to appropriate type
            value = self._convert_value(value)
            self.set(key, value)
            logging.info(f'Config override: {key} = {value}')
            i += 1

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return self._config.copy()

    def __getitem__(self, key: str) -> Any:
        """Allow dict-style access."""
        return self.get(key)

    def __setitem__(self, key: str, value: Any) -> None:
        """Allow dict-style setting."""
        self.set(key, value)

    def __contains__(self, key: str) -> bool:
        """Check if key exists."""
        return self.get(key) is not None

    def __repr__(self) -> str:
        """String representation."""
        return f'Config({self._config})'

    def _deep_update(self, base: Dict, update: Dict) -> None:
        """Recursively update nested dictionary."""
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_update(base[key], value)
            else:
                base[key] = value

    def _convert_value(self, value: str) -> Union[int, float, bool, str, None]:
        """Convert string value to appropriate type."""
        # Try None
        if value.lower() == 'none' or value.lower() == 'null':
            return None

        # Try bool
        if value.lower() == 'true':
            return True
        if value.lower() == 'false':
            return False

        # Try int
        try:
            return int(value)
        except ValueError:
            pass

        # Try float
        try:
            return float(value)
        except ValueError:
            pass

        # Return as string
        return value


def merge_configs(base_config: Union[str, Config], 
                  override_config: Optional[Union[str, Config]] = None) -> Config:
    """Merge two configurations.

    Args:
        base_config: Base configuration (path or Config)
        override_config: Override configuration (path or Config)

    Returns:
        Merged Config
    """
    if isinstance(base_config, str):
        base = Config.from_yaml(base_config)
    else:
        base = base_config

    if override_config is None:
        return base

    if isinstance(override_config, str):
        override = Config.from_yaml(override_config)
    else:
        override = override_config

    base.update(override)
    return base
