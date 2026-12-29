"""Optional full-data LeWM pretraining. Retain only the three downstream modules."""

import ctypes
import hashlib
import importlib
import json
import mmap
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import stable_worldmodel as swm
import torch
from torch.utils.data import Subset

from changejepa.data import Trajectories, native_controls, write_json
from changejepa.paths import LEWM

RELEASE_SPAN = 20


DATA_CONFIG = {"tworoom": "tworoom", "reacher": "dmc", "pusht": "pusht", "cube": "ogb"}


class EpisodeClipIndex:
    """Index every upstream sliding start in a list of episode prefixes."""

    def __init__(self, prefixes, span=RELEASE_SPAN):
        episodes, lengths = np.asarray(sorted(prefixes), dtype=np.int64).T
        self.episodes = episodes
        self.boundaries = np.r_[0, np.cumsum(lengths - span + 1)]

    def __len__(self):
        return int(self.boundaries[-1])

    def __getitem__(self, index):
        episode = int(np.searchsorted(self.boundaries, index, side="right")) - 1
        return int(self.episodes[episode]), int(index - self.boundaries[episode])


class RegisteredHDF5(swm.data.HDF5Dataset):
    def __init__(self, path, training, validation, controls, blosc_library=None, *, num_steps=4):
        super().__init__(
            path=path,
            frameskip=5,
            num_steps=num_steps,
            keys_to_load=["pixels", "action"],
            keys_to_cache=["action"],
        )
        if self.span != self.frameskip * num_steps:
            raise ValueError("The released HDF5 window span changed")
        self.read_span = RELEASE_SPAN if num_steps == 4 else self.frameskip * (num_steps - 1) + 1
        self.clip_indices = EpisodeClipIndex([*training, *validation], self.read_span)
        self.training_clips = len(EpisodeClipIndex(training, self.read_span))
        self.training_prefix = training
        self.validation_prefix = validation
        self.training_controls = controls
        self.blosc_library = blosc_library
        self.rgb_mapping = None
        self.rgb_checked_clips = 0
        if blosc_library:
            self.rgb_checked_clips = self.verify_rgb_reader()

    def get_col_data(self, key):
        if key == "action":
            return self.training_controls
        return super().get_col_data(key)

    def partitions(self):
        # Index the separate episodes even when their physical rows interleave.
        train = RegisteredHDF5Partition(self, self.training_prefix)
        validation = RegisteredHDF5Partition(self, self.validation_prefix)
        return train, validation

    def verify_rgb_reader(self):
        self._open()
        pixels = self.h5_file["pixels"]
        filters = pixels.id.get_create_plist()
        if (
            pixels.dtype != np.uint8
            or pixels.chunks[1:] != pixels.shape[1:]
            or filters.get_nfilters() != 1
            or filters.get_filter(0)[0] != 32001
        ):
            raise ValueError("The selective decoder requires the recorded uint8 Blosc HDF5 layout")
        for index in np.linspace(0, self.training_clips - 1, 12, dtype=int):
            episode, start = self.clip_indices[index]
            stop = start + self.read_span
            official = super()._load_slice(episode, start, stop)
            selective = self._load_slice(episode, start, stop)
            if not torch.equal(official["pixels"], selective["pixels"]) or not torch.allclose(
                official["action"], selective["action"], rtol=0, atol=0, equal_nan=True
            ):
                raise ValueError("Selective RGB decoding disagrees with the official HDF5 reader")
        self.h5_file.close()
        self.h5_file = None
        return 12

    def __getstate__(self):
        state = super().__getstate__()
        state["rgb_mapping"] = None
        return state

    @lru_cache(maxsize=4096)  # noqa: B019  Each worker owns one dataset for its lifetime.
    def stored_chunk(self, row):
        pixels = self.h5_file["pixels"]
        info = pixels.id.get_chunk_info_by_coord((row, 0, 0, 0))
        if info.byte_offset is None or info.byte_offset + info.size > self.rgb_mapping.size:
            raise ValueError(f"Invalid RGB chunk at native row {row}")
        if not info.filter_mask:
            nbytes = ctypes.c_size_t()
            pointer = self.rgb_mapping.ctypes.data + info.byte_offset
            _, validate = blosc_functions(self.blosc_library)
            if validate(pointer, info.size, ctypes.byref(nbytes)) != 0 or nbytes.value != np.prod(
                pixels.chunks
            ):
                raise ValueError(f"Invalid compressed RGB data at native row {row}")
        return info

    def _load_slice(self, episode, start, stop):
        if not self.blosc_library:
            return super()._load_slice(episode, start, stop)
        self._open()
        rgb = self.h5_file["pixels"]
        if self.rgb_mapping is None:
            self.rgb_mapping = np.memmap(self.h5_path, dtype=np.uint8, mode="r")
            self.rgb_mapping._mmap.madvise(mmap.MADV_RANDOM)
        chunk_rows = rgb.chunks[0]
        first, last = int(self.offsets[episode]) + start, int(self.offsets[episode]) + stop
        rows = range(first, last, self.frameskip)
        frames = np.empty((len(rows), *rgb.shape[1:]), dtype=np.uint8)
        frame_bytes = frames[0].nbytes
        decode, _ = blosc_functions(self.blosc_library)
        for frame, row in zip(frames, rows):
            chunk, offset = divmod(row, chunk_rows)
            info = self.stored_chunk(chunk * chunk_rows)
            start_byte = offset * frame_bytes
            pointer = self.rgb_mapping.ctypes.data + info.byte_offset
            if info.filter_mask:
                if start_byte + frame_bytes > info.size:
                    raise ValueError(f"Invalid uncompressed RGB frame at raw row {row}")
                ctypes.memmove(frame.ctypes.data, pointer + start_byte, frame_bytes)
            elif decode(pointer, start_byte, frame_bytes, frame.ctypes.data) != frame_bytes:
                raise ValueError(f"Cannot decode the Blosc RGB frame at raw row {row}")
        sample = {
            "pixels": torch.from_numpy(frames).permute(0, 3, 1, 2),
            "action": torch.from_numpy(self._cache["action"][first:last]),
        }
        return self.transform(sample) if self.transform else sample


@lru_cache(maxsize=1)
def blosc_functions(library):
    native = ctypes.CDLL(str(library))
    getitem = native.blosc_getitem
    getitem.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    getitem.restype = ctypes.c_int
    validate = native.blosc_cbuffer_validate
    validate.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t))
    validate.restype = ctypes.c_int
    return getitem, validate


class RegisteredHDF5Partition(Subset):
    def __init__(self, dataset, prefixes):
        self.dataset = dataset
        self.indices = EpisodeClipIndex(prefixes)

    def __getitem__(self, index):
        episode, start = self.indices[index]
        batch = self.dataset._load_slice(episode, start, start + RELEASE_SPAN)
        batch["action"] = batch["action"].reshape(self.dataset.num_steps, -1)
        return batch

    def __getitems__(self, indices):
        return [self[index] for index in indices]


def legacy_vit_keys(state):
    """Translate the newer ViT layer names to the evaluation runtime's names."""
    layer_names = {
        "attention.q_proj": "attention.attention.query",
        "attention.k_proj": "attention.attention.key",
        "attention.v_proj": "attention.attention.value",
        "attention.o_proj": "attention.output.dense",
        "mlp.fc1": "intermediate.dense",
        "mlp.fc2": "output.dense",
        "layernorm_before": "layernorm_before",
        "layernorm_after": "layernorm_after",
    }
    converted = {}
    prefix = "encoder.layers."
    for key, value in state.items():
        if key.startswith(prefix):
            layer, _, parameter = key[len(prefix) :].partition(".")
            module, _, name = parameter.rpartition(".")
            key = f"encoder.encoder.layer.{layer}.{layer_names[module]}.{name}"
        if key in converted:
            raise ValueError(f"Duplicate LeWM checkpoint weight {key}")
        converted[key] = value
    return converted


def train(args, protocol, dose, controls):
    from changejepa import compat

    compat.patch_environment()
    sys.path.insert(0, str(LEWM))
    official = importlib.import_module("train")
    if Path(official.__file__).resolve().parent != LEWM:
        raise RuntimeError("Cannot locate packaged LeWM trainer")
    import lightning as pl
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    pl.seed_everything(protocol["seed"], workers=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    training = RegisteredHDF5(
        args.dataset, dose["episodes"], protocol["validation"], controls, args.blosc_library
    )
    if training.training_clips != dose["lewm_sliding_clips"]:
        raise ValueError("Upstream sliding starts disagree with the registered budget")

    config_name = DATA_CONFIG[protocol["task"]]
    overrides = [
        f"data={config_name}",
        f"seed={protocol['seed']}",
        "subdir=.",
        "trainer.devices=1",
        "trainer.max_epochs=10",
        "+trainer.enable_progress_bar=false",
        "+trainer.enable_model_summary=false",
        f"num_workers={args.workers}",
        "loader.prefetch_factor=2",
        "data.dataset.keys_to_load=[pixels,action]",
        "data.dataset.keys_to_cache=[action]",
        "wandb.enabled=false",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(LEWM / "config/train")):
        config = compose(config_name="lewm", overrides=overrides)
    if args.check:
        sample = training.partitions()[0][0]
        assert sample["pixels"].shape[0] == 4 and sample["action"].shape[0] == 4
        with open_dict(config):
            config.model.action_encoder.input_dim = 5 * controls.shape[-1]
        import hydra

        model = hydra.utils.instantiate(config.model)
        filtered = legacy_vit_keys(
            {
                k: v
                for k, v in model.state_dict().items()
                if k.startswith(("encoder.", "action_encoder.", "projector."))
            }
        )
        if not all(
            any(k.startswith(name + ".") for k in filtered)
            for name in ("encoder", "action_encoder", "projector")
        ):
            raise ValueError("Unexpected LeWM structure")
        print("Pretraining input and model verified", protocol["task"], len(filtered))
        return
    start = time.perf_counter()
    history = []
    actions = torch.from_numpy(controls)

    class LastWeights(pl.Callback):
        def __init__(self, run_name, cfg, epoch_interval):
            self.config = cfg

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if batch_idx == 0 or (batch_idx + 1) % 100 == 0:
                print(
                    "Official LeWM epoch",
                    trainer.current_epoch + 1,
                    "step",
                    trainer.global_step,
                    "seconds",
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )

        def on_train_epoch_end(self, trainer, pl_module):
            epoch = trainer.current_epoch + 1
            metrics = {
                name: float(value)
                for name, value in trainer.callback_metrics.items()
                if value.numel() == 1
            }
            history.append(
                {"epoch": epoch, "optimizer_steps": trainer.global_step, "losses": metrics}
            )
            write_json(args.output / "history.json", history)
            if epoch != trainer.max_epochs:
                return
            selected = legacy_vit_keys(
                {
                    k: v.detach().cpu()
                    for k, v in pl_module.model.state_dict().items()
                    if k.startswith(("encoder.", "action_encoder.", "projector."))
                }
            )
            path = args.output / "encoders.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(selected, tmp)
            tmp.replace(path)
            write_json(
                args.output / "training.json",
                {
                    "seed": protocol["seed"],
                    "task": protocol["task"],
                    "epochs": epoch,
                    "action_scaler": {
                        "mean": actions.mean(0).tolist(),
                        "std": actions.std(0).tolist(),
                        "transitions": len(controls),
                    },
                    "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "seconds": time.perf_counter() - start,
                    "history": history,
                },
            )

    official_trainer = pl.Trainer

    def train_with_last_weights(*positional, **keywords):
        keywords["enable_checkpointing"] = False
        keywords["default_root_dir"] = str(args.output)
        return official_trainer(*positional, **keywords)

    os.environ["STABLEWM_HOME"] = str(args.output)
    os.environ["LOCAL_DATASET_DIR"] = str(args.dataset.parent)
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
    with (
        patch.object(official.swm.data, "load_dataset", return_value=training),
        patch.object(
            official.spt.data, "random_split", side_effect=lambda *a, **kw: training.partitions()
        ),
        patch.object(official, "SaveCkptCallback", LastWeights),
        patch.object(official, "pl", SimpleNamespace(Trainer=train_with_last_weights)),
    ):
        official.run.__wrapped__(config)
    if not (args.output / "training.json").is_file():
        raise RuntimeError("The official trainer did not reach the prescribed final epoch")


def run(a):
    cfg = json.loads((a.weights / a.task / f"split{a.split}" / "config.json").read_text())
    a.dataset = a.dataset.resolve()
    protocol = {"task": a.task, "seed": cfg["partition"], "validation": cfg["validation"]}
    dose = {"episodes": cfg["train"], "lewm_sliding_clips": cfg["clips"]}
    with Trajectories(a.dataset) as ds:
        if any(ds.episodes[i].length != n for i, n in cfg["train"] + cfg["validation"]):
            raise ValueError("Episode lengths differ from split")
        controls = native_controls(ds, cfg["train"])
    train(a, protocol, dose, controls)
