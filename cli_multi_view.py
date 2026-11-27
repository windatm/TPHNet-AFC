"""CLI entrypoint for multiview (TPHNet + Graph) training."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import torch
import yaml

from runner_multi_view import run_multiview_training
from malware_clf.utils.logging import get_logger

logger = get_logger(__name__)

SEQUENCE_VIEW_KEY = "tphnet"


def _load_yaml(path: str | Path) -> dict:
    path = Path(path).expanduser()
 
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
 
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
 
    if not isinstance(config, Mapping):
        raise ValueError(f"Config must contain a YAML mapping: {path}")
 
    return dict(config)

def _load_referenced_yaml(owner_path: str | Path, owner_cfg: dict, key: str) -> dict:
    value = owner_cfg.get(key)
 
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{owner_path} must define a non-empty path for {key!r}"
        )
 
    target = Path(value).expanduser()
 
    # Allow paths relative to the manifest as well as absolute paths.
    if not target.is_absolute():
        target = Path(owner_path).expanduser().resolve().parent / target
 
    return _load_yaml(target)

def _validate_section(config: dict, config_name: str, section_name: str) -> None:
    if section_name not in config:
        raise ValueError(
            f"{config_name} config is missing top-level "
            f"section {section_name!r}; found: {list(config)}"
        )
    if not isinstance(config[section_name], Mapping):
        raise ValueError(
            f"{config_name}.{section_name} must be a mapping, "
            f"got {type(config[section_name]).__name__}"
        )


def _resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() is false. "
            "Use --device cpu or --device auto."
        )

    return requested


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the multiview TPHNet + Graph classifier."
    )
    parser.add_argument("--data", required=True, help="Path to multiview data.yaml")
    parser.add_argument("--model", required=True, help="Path to multiview model.yaml")
    parser.add_argument("--train", required=True, help="Path to multiview train.yaml")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override the output directory in multi_view_train.yaml.",
    )

    output_dir = args.output_dir or train_cfg.get("output_dir", "../results/multiview")

    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Training device (default: auto-select CUDA when available).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional explicit run name; otherwise the runner chooses one.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)

    data_manifest = _load_yaml(args.data)
    model_manifest = _load_yaml(args.model)
    train_cfg = _load_yaml(args.train)

    data_cfg = {
        "tphnet": _load_referenced_yaml(
            args.data,
            data_manifest,
            "tphnet_data_config",
        ),
        "graph": _load_referenced_yaml(
            args.data,
            data_manifest,
            "graph_data_config",
        ),
    }

    tphnet_model_cfg = _load_referenced_yaml(
        args.model,
        model_manifest,
        "tphnet_view_model_config",
    )
    graph_model_cfg = _load_referenced_yaml(
        args.model,
        model_manifest,
        "graph_view_model_config",
    )

    model_cfg = {
        "tphnet": tphnet_model_cfg,
        "graph": graph_model_cfg,
        "fusion": {
            "type": model_manifest["fusion_type"],
            "num_classes": model_manifest["num_classes"],
            "dropout": model_manifest["dropout"],
        },
    }

    for key in ("fusion_type", "num_classes", "dropout"):
        if key not in model_manifest:
            raise ValueError(f"{args.model} is missing required key {key!r}")

    for config_name, config in (
        ("data", data_cfg),
        ("model", model_cfg),
        ("train", train_cfg),
    ):
        _validate_section(config, config_name, SEQUENCE_VIEW_KEY)
        _validate_section(config, config_name, "graph")

    # The model config also needs the fusion settings used to build FusionLayer.
    _validate_section(model_cfg, "model", SEQUENCE_VIEW_KEY)
    _validate_section(model_cfg, "model", "fusion")

    device = _resolve_device(args.device)

    logger.info(
        "Loaded multiview configs: data=%s model=%s train=%s device=%s",
        args.data,
        args.model,
        args.train,
        device,
    )

    run_multiview_training(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        graph_cfg=graph_cfg,
        train_cfg=train_cfg,
        graph_records=graph_records,
        graph_resources=graph_resources,
        device=device,
    )

    if not isinstance(results, Mapping):
        raise TypeError(
            "run_multiview_training() must return a mapping of results, "
            f"got {type(results).__name__}"
        )

    logger.info(
        "Multiview training complete. Final test metrics: %s",
        results.get("test_metrics"),
    )

from collections.abc import Mapping

if __name__ == "__main__":
    main()
