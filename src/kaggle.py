"""Evaluate two saved LoRA checkpoints on the same PEFT model without retraining."""

import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from importlib import metadata, resources
from pathlib import Path

from .prompts import DIRECT_PROMPT
from .report import assess, choose_epoch, plot_history, training_report, write_results

PROTOCOL_VERSION = 2
SCORER_VERSION = "fincalc-strict-wrapper-v1"
GENERATION_FIELDS = ("input_tokens", "completion_tokens", "hit_limit", "batch_seconds_per_item")
SELECTION_RULE = "Highest dev strict correct count, epoch 1 wins ties"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_protocol_version(path):
    if path.exists():
        previous = read_json(path)
        if not isinstance(previous, dict) or previous.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError(
                f"{path} uses an older or unsupported evaluation protocol. "
                "Keep this archive for offline analysis and use a new output folder."
            )


def freeze(path, settings):
    if path.exists():
        if read_json(path) != settings:
            raise ValueError(f"Settings changed since {path}. Use a new output folder.")
    else:
        path.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def known(*values):
    for value in values:
        if isinstance(value, str) and value:
            return value
    return "unknown"


def runtime_identity(model, tokenizer, config):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base_config = getattr(base, "config", None)
    init = getattr(tokenizer, "init_kwargs", None) or {}
    identity = {
        "base_model": known(getattr(base_config, "_name_or_path", None),
                            getattr(base, "name_or_path", None)),
        "base_revision": known(getattr(base_config, "_commit_hash", None)),
        "tokenizer": known(getattr(tokenizer, "name_or_path", None), init.get("name_or_path")),
        "tokenizer_revision": known(init.get("_commit_hash"), init.get("revision")),
    }
    for field, actual in identity.items():
        requested = config.get("revision" if field.endswith("revision") else "model")
        if requested and actual != "unknown" and actual != requested:
            raise ValueError(
                f"Loaded {field} is {actual}, but training used {requested}. "
                "Load the original model and tokenizer and use a new output folder."
            )
    return identity


def append_batch(path, rows):
    """Atomically replace the prediction file with its previous rows and a new batch."""
    previous = path.read_bytes() if path.exists() else b""
    if previous and not previous.endswith(b"\n"):
        previous += b"\n"
    added = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
        ) as f:
            temporary = Path(f.name)
            f.write(previous + added)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def render(tokenizer, template, case, demos=(), system=None):
    messages = [] if system is None else [{"role": "system", "content": system}]
    for item in demos:
        user = template.format(question=item["question"], evidence=item["evidence"])
        messages.extend([{"role": "user", "content": user},
                         {"role": "assistant", "content": item["program"]}])
    user = template.format(question=case["question"], evidence=case["evidence"])
    messages.append({"role": "user", "content": user})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@contextmanager
def active_model(model, adapter):
    """Use the identical quantized backbone for E1–E3, and restore previous adapter."""
    previous = model.active_adapter
    if adapter is None:
        with model.disable_adapter():
            model.eval()
            yield
    else:
        try:
            model.set_adapter(adapter)
            model.eval()
            yield
        finally:
            model.set_adapter(previous)
            model.eval()


def generate(model, tokenizer, prompts, max_new_tokens):
    import torch

    device = model.get_input_embeddings().weight.device
    old_side = tokenizer.padding_side
    try:
        tokenizer.padding_side = "left"
        batch = tokenizer(prompts, padding=True, add_special_tokens=False, truncation=False,
                          return_tensors="pt").to(device)
    finally:
        tokenizer.padding_side = old_side
    width = batch["input_ids"].shape[1]
    context = getattr(model.config, "max_position_embeddings", None)
    if context and width + max_new_tokens > context:
        raise ValueError(f"Context limit exceeded ({width} input tokens). No truncation applied.")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**batch, do_sample=False, num_beams=1, use_cache=True,
                                max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                                return_dict_in_generate=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    endings = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    stops = set(endings if isinstance(endings, (list, tuple)) else [endings])
    lengths = batch["attention_mask"].sum(1).tolist()
    records = []
    for ids, n in zip(output[:, width:].tolist(), lengths):
        end = next((j for j, token in enumerate(ids) if token in stops), None)
        content = ids[:end]
        records.append(dict(raw=tokenizer.decode(content, skip_special_tokens=True),
                            input_tokens=n, completion_tokens=len(content),
                            hit_limit=end is None and len(content) >= max_new_tokens,
                            batch_seconds_per_item=seconds / len(prompts)))
    return records


class Evaluation:
    """Use after training, with a PEFT model and the tokenizer from the training session."""

    def __init__(self, model, tokenizer, run_dir="/kaggle/working/E4",
                 output="/kaggle/working/fincalc-eval-v2", *, system=None,
                 batch_size=4, max_new_tokens=96, cases_path=None):
        self.model, self.tokenizer = model, tokenizer
        self.run_dir, self.output = Path(run_dir), Path(output)
        check_protocol_version(self.output / "protocol.json")
        self.config = read_json(self.run_dir / "config.json")
        identity = runtime_identity(model, tokenizer, self.config)
        self.template = self.config["prompt"]
        if not all(key in self.template for key in ("{evidence}", "{question}")):
            raise ValueError("Check the saved prompt placeholders against your training notebook.")
        if batch_size < 1 or max_new_tokens < 1:
            raise ValueError("Batch size and generation limit must be positive")
        self.system, self.batch_size, self.limit = system, batch_size, max_new_tokens
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        data = (Path(cases_path) if cases_path else resources.files(__package__) / "cases.json")
        payload = data.read_bytes()
        self.cases = json.loads(payload)
        if self.cases.get("evidence_format") != "ordered-text-only-v2":
            raise ValueError("Expected the rebuilt evaluation data without source labels.")
        if self.config["dataset_commit"] != self.cases["revision"]:
            raise ValueError("Dataset revision differs from training. Check config.json.")
        self.adapters = {}
        hashes, config_hashes = self._adapter_hashes()
        for epoch in ("epoch_1", "epoch_2"):
            self.adapters[epoch] = f"fc_{epoch}_{hashes[epoch][:10]}_{config_hashes[epoch][:10]}"
        if hashes["epoch_1"] == hashes["epoch_2"]:
            print("Warning: identical checkpoint files. Confirm both paths and training updates.")
        self.settings = dict(protocol_version=PROTOCOL_VERSION, scorer_version=SCORER_VERSION,
                             runtime_identity=identity, adapter_config_sha256=config_hashes,
                             training=self.config, program=self.template, direct=DIRECT_PROMPT,
                             evidence_format=self.cases["evidence_format"],
                             system=system, template=tokenizer.chat_template, batch_size=batch_size,
                             max_new_tokens=max_new_tokens, greedy=True, cases_sha256=digest(payload),
                             adapter_sha256=hashes, demo_ids=self.cases["policy"]["demonstrations"],
                             dev_ids=[r["id"] for r in self.cases["dev"]],
                             versions={d.name: d.version for d in metadata.distributions()
                                       if d.name in {"peft", "torch", "transformers", "bitsandbytes"}})
        self.output.mkdir(parents=True, exist_ok=True)
        self.model.eval()

    def _adapter_hashes(self):
        hashes, config_hashes = {}, {}
        for epoch in ("epoch_1", "epoch_2"):
            folder = self.run_dir / epoch
            weights = next((p for p in (folder / "adapter_model.safetensors",
                                        folder / "adapter_model.bin") if p.is_file()), None)
            if weights is None:
                raise FileNotFoundError(f"Missing adapter weights at {folder}")
            adapter_config = folder / "adapter_config.json"
            if not adapter_config.is_file():
                raise FileNotFoundError(f"Missing adapter configuration at {adapter_config}")
            hashes[epoch] = digest(weights.read_bytes())
            config_hashes[epoch] = digest(adapter_config.read_bytes())
        return hashes, config_hashes

    def _check_current(self):
        hashes, config_hashes = self._adapter_hashes()
        if (hashes != self.settings["adapter_sha256"]
                or config_hashes != self.settings["adapter_config_sha256"]):
            raise ValueError("Adapter files changed during evaluation. Use a new output folder.")
        if runtime_identity(self.model, self.tokenizer, self.config) != self.settings["runtime_identity"]:
            raise ValueError("Loaded model or tokenizer changed during evaluation. Use a new output folder.")

    def prompt(self, run, case):
        return render(self.tokenizer, DIRECT_PROMPT if run == "E1" else self.template,
                      case, self.cases["demos"] if run == "E3" else (), self.system)

    def preview(self):
        print("Model from training config:", self.config["model"], self.config["revision"])
        print("Train examples recorded:", self.config["training_examples"])
        print("Evidence:", self.settings["evidence_format"])
        print("New three-shot baseline (distinct from pilot):", self.settings["demo_ids"])
        print("Check this E2/E4 prompt against the training input before starting:")
        print(self.prompt("E2", self.cases["dev"][0]))
        history = training_report(self.run_dir, self.output)
        plot_history(history, self.output / "training_curves.png")

    def _scored_row(self, split, run, epoch, case, prompt, prediction):
        row = {key: prediction[key] for key in GENERATION_FIELDS if key in prediction}
        raw = prediction.get("raw")
        if not isinstance(raw, str):
            raise ValueError("Prediction raw output must be a string.")
        row.update(assess(run, case, raw))
        row.update(split=split, epoch=epoch, prompt_hash=digest(prompt.encode()))
        return row

    def _read_cache(self, split, run, epoch=None):
        """Read and rescore saved predictions without generating any outputs."""
        cases = {item["id"]: item for item in self.cases[split]}
        if len(cases) != len(self.cases[split]):
            raise ValueError("Duplicate evaluation IDs")
        path = self.output / f"{split}_{run}.jsonl"
        saved = {}
        if not path.exists():
            return saved
        lines = path.read_bytes().split(b"\n")
        if lines and lines[-1] == b"":
            lines.pop()
        for number, line in enumerate(lines, 1):
            location = f"{path}, line {number}"
            recovery = "Keep the original file and use a new output folder, or restore a valid backup."
            try:
                r = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"Malformed or incomplete prediction at {location}. {recovery}") from error
            if not isinstance(r, dict):
                raise ValueError(f"Invalid prediction at {location}. {recovery}")
            key = r.get("id")
            if not isinstance(key, str) or key not in cases or key in saved:
                raise ValueError(f"Unknown or duplicate prediction ID at {location}. {recovery}")
            case = cases[key]
            prompt = self.prompt(run, case)
            if (r.get("run") != run or r.get("split") != split or "epoch" not in r
                    or r["epoch"] != epoch or r.get("prompt_hash") != digest(prompt.encode())):
                raise ValueError(f"Invalid or stale predictions at {location}. {recovery}")
            try:
                fresh = self._scored_row(split, run, epoch, case, prompt, r)
            except ValueError as error:
                raise ValueError(f"Invalid prediction at {location}: {error} {recovery}") from error
            for field in ("gold_exe_ans", "gold_program", "steps", "group"):
                if field not in r or r[field] != fresh[field]:
                    raise ValueError(f"Stale reference field {field} at {location}. {recovery}")
            saved[key] = fresh
        return saved

    def _predict(self, split, run, epoch=None):
        cases = self.cases[split]
        saved = self._read_cache(split, run, epoch)
        path = self.output / f"{split}_{run}.jsonl"
        remaining = [item for item in cases if item["id"] not in saved]
        if remaining:
            adapter = self.adapters[epoch] if epoch else None
            if adapter and adapter not in self.model.peft_config:
                self.model.load_adapter(str(self.run_dir / epoch), adapter_name=adapter,
                                        is_trainable=False)
            with active_model(self.model, adapter):
                for start in range(0, len(remaining), self.batch_size):
                    items = remaining[start:start + self.batch_size]
                    texts = [self.prompt(run, item) for item in items]
                    predictions = generate(self.model, self.tokenizer, texts, self.limit)
                    rows = [self._scored_row(split, run, epoch, item, text, pred)
                            for item, text, pred in zip(items, texts, predictions, strict=True)]
                    append_batch(path, rows)
                    for row in rows:
                        saved[row["id"]] = row
                    if start == 0 or len(saved) % 100 < self.batch_size or len(saved) == len(cases):
                        print(f"{split} {run}: {len(saved)}/{len(cases)}", flush=True)
        return [saved[item["id"]] for item in cases]

    def development(self):
        self._check_current()
        protocol = self.output / "protocol.json"
        check_protocol_version(protocol)
        if not protocol.exists():
            previous = sorted(self.output.glob("*.jsonl"))
            selection = self.output / "selection.json"
            if selection.exists():
                previous.append(selection)
            if previous:
                raise ValueError(
                    f"{self.output} contains saved evaluation results but is missing protocol.json. "
                    "Restore the original protocol.json or use a new output folder."
                )
        freeze(protocol, self.settings)
        runs = {name: self._predict("dev", name, name if name.startswith("epoch_") else None)
                for name in ("E2", "E3", "epoch_1", "epoch_2")}
        write_results(self.output, "dev", runs)
        best = choose_epoch(runs)
        freeze(self.output / "selection.json",
               dict(selected=best, rule=SELECTION_RULE))
        print("Selected", best, "on development only")
        return best

    def final(self):
        selection = self.output / "selection.json"
        if not selection.exists():
            raise RuntimeError("Complete development() before final().")
        self._check_current()
        protocol = self.output / "protocol.json"
        check_protocol_version(protocol)
        if not protocol.exists():
            raise ValueError(f"Missing {protocol}. Use a new output folder and run development().")
        if read_json(protocol) != self.settings:
            raise ValueError(f"Settings changed since {protocol}. Use a new output folder.")

        dev = {}
        for name in ("E2", "E3", "epoch_1", "epoch_2"):
            epoch = name if name.startswith("epoch_") else None
            saved = self._read_cache("dev", name, epoch)
            missing = [item["id"] for item in self.cases["dev"] if item["id"] not in saved]
            if missing:
                raise ValueError(
                    f"Development results for {name} are incomplete ({len(missing)} missing). "
                    "Complete development() before final()."
                )
            dev[name] = [saved[item["id"]] for item in self.cases["dev"]]
        best = choose_epoch(dev)
        recorded = read_json(selection)
        if recorded != dict(selected=best, rule=SELECTION_RULE):
            raise ValueError(
                f"{selection} disagrees with the development results, which select {best}. "
                "Keep the original files and use a new output folder, or restore a valid backup."
            )

        plan = (("test", ("E1", "E2", "E3", "E4")),
                ("diagnostic", ("E2", "E3", "E4")))
        for split, names in plan:
            for name in names:
                self._read_cache(split, name, best if name == "E4" else None)
        for split, names in plan:
            runs = {name: self._predict(split, name, best if name == "E4" else None)
                    for name in names}
            write_results(self.output, split, runs)
        print("Evaluation files:", self.output)
