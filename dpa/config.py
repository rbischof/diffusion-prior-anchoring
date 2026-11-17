"""YAML configs with inheritance (`base: other.yaml`, relative to the file) and command-line overrides
(`key.sub=value`, the value parsed as YAML)."""
from pathlib import Path

import yaml


class Config(dict):
    """A dict whose keys are also attributes (nested)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e


def _wrap(d):
    return Config({k: _wrap(v) for k, v in d.items()}) if isinstance(d, dict) else d


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path, overrides: list[str] = ()) -> Config:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    if "base" in cfg:
        cfg = _merge(dict(load_config(path.parent / cfg.pop("base"))), cfg)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} is not key=value")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return _wrap(cfg)
