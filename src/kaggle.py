"""Compare the base model and the fine-tuned checkpoints on the same questions."""

import json
from contextlib import nullcontext
from pathlib import Path

from .prompts import DIRECT_PROMPT
from .report import assess, choose_epoch, write_results


def generate(model, tokenizer, prompts, max_new_tokens):
    import torch  # imported here so the tests run without PyTorch

    batch = tokenizer(prompts, padding=True, padding_side="left", add_special_tokens=False,
                      return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**batch, do_sample=False, num_beams=1, use_cache=True,
                                max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
    completions = output[:, batch["input_ids"].shape[1]:]
    stop_tokens = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    return [
        {"raw": tokenizer.decode(tokens, skip_special_tokens=True),
         "hit_limit": tokens[-1].item() not in stop_tokens}
        for tokens in completions
    ]


class Evaluation:
    """Call development() to choose an epoch, then final() to run the test set."""

    def __init__(self, model, tokenizer, run_dir, output, cases_path,
                 batch_size=4, max_new_tokens=96):
        self.model = model
        self.tokenizer = tokenizer
        self.run_dir = Path(run_dir)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.cases = json.loads(Path(cases_path).read_text(encoding="utf-8"))
        config = json.loads((self.run_dir / "config.json").read_text(encoding="utf-8"))
        self.program_prompt = config["prompt"]

    def prompt(self, run, case):
        template = DIRECT_PROMPT if run == "E1" else self.program_prompt
        messages = []
        if run == "E3":
            for demo in self.cases["demos"]:
                messages.append({"role": "user", "content": template.format(
                    question=demo["question"], evidence=demo["evidence"])})
                messages.append({"role": "assistant", "content": demo["program"]})
        messages.append({"role": "user", "content": template.format(
            question=case["question"], evidence=case["evidence"])})
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

    def predict(self, split, run, epoch=None):
        """Run one setup on one split. Without an epoch, the adapter is switched off."""
        if epoch:
            if epoch not in self.model.peft_config:
                self.model.load_adapter(str(self.run_dir / epoch), adapter_name=epoch)
            self.model.set_adapter(epoch)
        self.model.eval()

        cases = self.cases[split]
        rows = []
        with nullcontext() if epoch else self.model.disable_adapter():
            for start in range(0, len(cases), self.batch_size):
                batch = cases[start:start + self.batch_size]
                prompts = [self.prompt(run, case) for case in batch]
                outputs = generate(self.model, self.tokenizer, prompts, self.max_new_tokens)
                for case, result in zip(batch, outputs):
                    rows.append({**assess(run, case, result["raw"]), "hit_limit": result["hit_limit"]})
                if len(rows) % 100 == 0 or len(rows) == len(cases):
                    print(f"{split} {run}: {len(rows)}/{len(cases)}", flush=True)

        with (self.output / f"{split}_{run}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return rows

    def development(self):
        runs = {
            "E2": self.predict("dev", "E2"),
            "E3": self.predict("dev", "E3"),
            "epoch_1": self.predict("dev", "epoch_1", "epoch_1"),
            "epoch_2": self.predict("dev", "epoch_2", "epoch_2"),
        }
        write_results(self.output, "dev", runs)
        best = choose_epoch(runs)
        (self.output / "selection.json").write_text(json.dumps({"selected": best}), encoding="utf-8")
        print("Selected", best)
        return best

    def final(self):
        selection = json.loads((self.output / "selection.json").read_text(encoding="utf-8"))
        best = selection["selected"]
        for split, names in (("test", ("E1", "E2", "E3", "E4")),
                             ("diagnostic", ("E2", "E3", "E4"))):
            runs = {name: self.predict(split, name, best if name == "E4" else None)
                    for name in names}
            write_results(self.output, split, runs)
