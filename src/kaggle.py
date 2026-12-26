"""Evaluate two saved LoRA checkpoints on the same PEFT model without retraining."""

import hashlib
import json
import time
from contextlib import contextmanager
from importlib import metadata, resources
from pathlib import Path

from .prompts import DIRECT_PROMPT
from .report import assess, choose_epoch, plot_history, training_report, write_results


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(path, settings):
    if path.exists():
        if read_json(path) != settings:
            raise ValueError(f"Settings changed since {path}. Use a new output folder.")
    else:
        path.write_text(json.dumps(settings, indent=2), encoding="utf-8")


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
        self.output.mkdir(parents=True, exist_ok=True)
        self.config = read_json(self.run_dir / "config.json")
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
        hashes = {}
        for epoch in ("epoch_1", "epoch_2"):
            folder = self.run_dir / epoch
            weights = next((p for p in (folder / "adapter_model.safetensors",
                                        folder / "adapter_model.bin") if p.is_file()), None)
            if weights is None:
                raise FileNotFoundError(f"Missing adapter weights at {folder}")
            hashes[epoch] = digest(weights.read_bytes())
            self.adapters[epoch] = f"fc_{epoch}_{hashes[epoch][:10]}"
        if hashes["epoch_1"] == hashes["epoch_2"]:
            print("Warning: identical checkpoint files. Confirm both paths and training updates.")
        self.settings = dict(training=self.config, program=self.template, direct=DIRECT_PROMPT,
                             evidence_format=self.cases["evidence_format"],
                             system=system, template=tokenizer.chat_template, batch_size=batch_size,
                             max_new_tokens=max_new_tokens, greedy=True, cases_sha256=digest(payload),
                             adapter_sha256=hashes, demo_ids=self.cases["policy"]["demonstrations"],
                             dev_ids=[r["id"] for r in self.cases["dev"]],
                             versions={d.name: d.version for d in metadata.distributions()
                                       if d.name in {"peft", "torch", "transformers", "bitsandbytes"}})
        self.model.eval()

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

    def _predict(self, split, run, epoch=None):
        cases = self.cases[split]
        prompts = {item["id"]: self.prompt(run, item) for item in cases}
        if len(prompts) != len(cases):
            raise ValueError("Duplicate evaluation IDs")
        path = self.output / f"{split}_{run}.jsonl"
        saved = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    key = r["id"]
                    if (key in saved or r["run"] != run or r["split"] != split
                            or r["epoch"] != epoch or r["prompt_hash"] != digest(prompts[key].encode())):
                        raise ValueError(f"Invalid or stale predictions at {path}")
                    saved[key] = r
        remaining = [item for item in cases if item["id"] not in saved]
        if remaining:
            adapter = self.adapters[epoch] if epoch else None
            if adapter and adapter not in self.model.peft_config:
                self.model.load_adapter(str(self.run_dir / epoch), adapter_name=adapter,
                                        is_trainable=False)
            with active_model(self.model, adapter), path.open("a", encoding="utf-8") as f:
                for start in range(0, len(remaining), self.batch_size):
                    items = remaining[start:start + self.batch_size]
                    texts = [prompts[item["id"]] for item in items]
                    predictions = generate(self.model, self.tokenizer, texts, self.limit)
                    for item, text, pred in zip(items, texts, predictions, strict=True):
                        row = assess(run, item, pred["raw"])
                        row.update(pred, split=split, epoch=epoch, prompt_hash=digest(text.encode()))
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        saved[item["id"]] = row
                    f.flush()
                    if start == 0 or len(saved) % 100 < self.batch_size or len(saved) == len(cases):
                        print(f"{split} {run}: {len(saved)}/{len(cases)}", flush=True)
        return [saved[item["id"]] for item in cases]

    def development(self):
        freeze(self.output / "protocol.json", self.settings)
        runs = {name: self._predict("dev", name, name if name.startswith("epoch_") else None)
                for name in ("E2", "E3", "epoch_1", "epoch_2")}
        write_results(self.output, "dev", runs)
        best = choose_epoch(runs)
        freeze(self.output / "selection.json",
               dict(selected=best, rule="Highest dev strict correct count, epoch 1 wins ties"))
        print("Selected", best, "on development only")
        return best

    def final(self):
        selection = self.output / "selection.json"
        if not selection.exists():
            raise RuntimeError("Complete development() before final().")
        freeze(self.output / "protocol.json", self.settings)
        best = read_json(selection)["selected"]
        for split, names in (("test", ("E1", "E2", "E3", "E4")),
                             ("diagnostic", ("E2", "E3", "E4"))):
            runs = {name: self._predict(split, name, best if name == "E4" else None)
                    for name in names}
            write_results(self.output, split, runs)
        print("Evaluation files:", self.output)
