"""Export metadata stays outside model inputs; original Stage I reader runs."""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import sys
import torch
from .common import read, sha

class Data:
    def __init__(self, cfg, split, tiny_states=0, paraphrases=False):
        # transformers probes optional package specs on first import. Complete
        # that probe before the read-only bridge supplies its temporary aliases.
        import transformers
        if cfg["generator"] not in sys.path:
            sys.path.insert(0, cfg["generator"])
        from datasetlab.export.stage1 import make_stage1_dataset
        self.dataset = make_stage1_dataset(cfg["dataset"], cfg["project"], cfg["bert"], split=split, img_size=cfg["img_size"], max_img_size=cfg["max_img_size"])
        self.rows = self.dataset.data
        self.indices = list(range(len(self.rows)))
        if tiny_states:
            ids = sorted({r["scene_state_id"] for r in self.rows})[:tiny_states]
            self.indices = [i for i,r in enumerate(self.rows) if r["scene_state_id"] in ids]
        if not self.indices:
            raise RuntimeError("EMPTY_STUDY_SPLIT " + split)
        self.split, self.paraphrases = split, paraphrases
        self.summary = dict(rows=len(self.indices), states=len({self.rows[i]["scene_state_id"] for i in self.indices}), layouts=len({self.rows[i]["layout_id"] for i in self.indices}), targets=dict(Counter(self.rows[i]["target_id"] for i in self.indices)), manifest_sha256=sha(Path(cfg["dataset"])/"MANIFEST.sha256"))

    def __len__(self): return len(self.indices)

    def __getitem__(self, index):
        original = self.indices[index]
        sample, target = self.dataset[original]
        row = self.rows[original]
        if self.paraphrases:
            names = {"cube":"colorful cube", "blue_coffee_mug":"blue coffee mug", "green_pear":"green pear", "red_soda_can":"red soda can", "yellow_cereal_box":"yellow cereal box"}
            patterns = {"object_name":"please locate the {}", "attribute_object":"show me the {}", "instruction":"the {}"}
            text = patterns[row["template_id"]].format(names[row["target_id"]])
            tokens = self.dataset.tokenizer(text.lower(), truncation=False)["input_ids"]
            if len(tokens) > 30: raise RuntimeError("PARAPHRASE_TOKEN_LIMIT")
            tokens = tokens + [0]*(30-len(tokens))
            sample = dict(sample, sentence=torch.tensor(tokens, dtype=torch.long), sentence_mask=torch.tensor([int(v!=0) for v in tokens], dtype=torch.long))
            row = dict(row, language=text, expression_kind="heldout_paraphrase")
        return sample, target, row

def collate(values, device):
    # The upstream reader returns NumPy token arrays, like its DataLoader's
    # default_collate. RGB and target masks are already tensors.
    samples = {key:torch.stack([torch.as_tensor(v[0][key]) for v in values]).to(device) for key in values[0][0]}
    targets = [{k:torch.as_tensor(v).to(device) for k,v in value[1].items()} for value in values]
    return samples, targets

class Sampler:
    def __init__(self, length, seed):
        self.length = length
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(length, generator=self.generator).tolist()
        self.cursor = 0

    def next(self):
        if self.cursor == self.length:
            self.order = torch.randperm(self.length, generator=self.generator).tolist(); self.cursor = 0
        result = self.order[self.cursor]; self.cursor += 1
        return result

    def state(self): return dict(order=self.order, cursor=self.cursor, generator=self.generator.get_state())
    def restore(self, state):
        self.order, self.cursor = state["order"], state["cursor"]
        self.generator.set_state(state["generator"])

def check_groups(cfg):
    root = Path(cfg["dataset"])
    states = [read_line for read_line in (read_json(line) for line in (root/"scene_states.jsonl").read_text(encoding="utf-8").splitlines())]
    assignments = {}
    for state in states:
        key, split = state["layout_id"], state["split"]
        if key in assignments and assignments[key] != split: raise RuntimeError("LAYOUT_SPLIT_LEAKAGE")
        assignments[key] = split
    groups = Counter(assignments.values())
    if min(groups.get("train",0), groups.get("val",0), groups.get("test",0)) == 0:
        raise RuntimeError("EMPTY_LAYOUT_SPLIT")
    return dict(group_counts=dict(groups), state_counts=dict(Counter(s["split"] for s in states)), layouts=len(assignments), states=len(states))

def read_json(line):
    import json
    return json.loads(line)
