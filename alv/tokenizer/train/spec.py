"""Codec specs (``configs/tokenizer/codec.yaml``) -> resolved configurations, codecs, artifact identities.

A spec holds the codec configuration without data paths: architecture (``model``), RVQ layout (``quantizer``),
loss weights (``loss``), the corpus split (``data``) and the recipe's seed and length (``training``). Data paths come
from the command line and are stored with the configuration in every checkpoint.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from alv.tokenizer.artifacts import sha256_file, sha256_json
from alv.tokenizer.codec import MotionCodec
from alv.tokenizer.contact import CapsuleFootContacts
from alv.tokenizer.physical import G1ForwardKinematics
from alv.tokenizer.pipeline import stats_artifact_hash
from alv.tokenizer.schemas import Config


def load_spec(path):
    """The spec mapping, validated as a configuration (paths are added by :func:`resolve_config`)."""
    spec = yaml.safe_load(Path(path).read_text())
    if not isinstance(spec, dict) or "paths" in spec:
        raise ValueError(f"{path} must be a codec spec mapping without data paths")
    Config.model_validate(spec)
    return spec


def spec_hash(spec):
    return sha256_json(Config.model_validate(spec).model_dump(mode="json", exclude={"paths"}))


def resolve_config(spec, *, index, stats, robot_xml, training_stats=None):
    """The spec with this machine's data paths."""
    paths = dict(index_path=str(index), stats_path=str(stats), robot_xml=str(robot_xml))
    if training_stats is not None:
        paths["training_stats_path"] = str(training_stats)
    return Config.model_validate({**spec, "paths": paths})


def build_codec(config):
    """A freshly initialized codec on CPU (seed the process first for reproducible weights)."""
    return MotionCodec(config)


def artifact_hashes(config):
    """The identities a checkpoint is bound to: corpus index, feature statistics, robot model, contact geometry
    and (when present) the training statistics."""
    p = config.paths
    hashes = dict(
        index=sha256_file(p["index_path"]),
        stats=stats_artifact_hash(p["stats_path"]),
        robot_model=G1ForwardKinematics.from_xml(p["robot_xml"]).xml_sha256,
        contact_geometry=CapsuleFootContacts.from_xml(p["robot_xml"]).geometry_hash,
    )
    if "training_stats_path" in p and Path(p["training_stats_path"]).is_file():
        hashes["training_statistics"] = sha256_file(p["training_stats_path"])
    return hashes


def load_checkpoint(path, device, weights="ema"):
    """(frozen codec, its configuration, payload summary) of a checkpoint written by ``alv.tokenizer.train.train``."""
    from alv.tokenizer.training import load_checkpoint_payload

    sidecar, payload = load_checkpoint_payload(path)
    config = sidecar.config
    model = build_codec(config)
    if weights == "ema":
        if payload.get("ema") is None:
            raise ValueError("checkpoint has no EMA weights (it precedes decoder adaptation); use --weights raw")
        model.load_state_dict(payload["ema"]["model"], strict=True)
    elif weights == "raw":
        model.load_state_dict(payload["model"], strict=True)
    else:
        raise ValueError("weights must be raw or ema")
    model.eval().requires_grad_(False).freeze_codebooks()
    info = dict(sha256=sidecar.payload_sha256, artifact_hashes=payload["artifact_hashes"], weights=weights,
                completed=int(payload["global_step"]))
    del payload
    return model.to(device), config, info
