"""Use the owning RefTR model and loss without modifying upstream files."""
from __future__ import annotations
import hashlib
from pathlib import Path
import sys
import torch

def build(cfg, checkpoint=None):
    project = str(Path(cfg["project"]).resolve())
    if project not in sys.path:
        sys.path.insert(0, project)
    from main import build_parser, set_reftr_defaults
    from RoboRefIt.models import build_reftr
    args = build_parser().parse_args([])
    args.bert_model = cfg["bert"]
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.img_size, args.max_img_size = cfg["img_size"], cfg["max_img_size"]
    set_reftr_defaults(args)
    model, criterion, _ = build_reftr(args)
    saved = torch.load(checkpoint or cfg["checkpoint"], map_location="cpu", weights_only=False)
    weights = saved.get("model", saved)
    errors = model.load_state_dict(weights, strict=False)
    allowed = {"lang_backbone.embeddings.position_ids", "lang_backbone.embeddings.token_type_ids"}
    if errors.missing_keys or set(errors.unexpected_keys)-allowed:
        raise RuntimeError("REFTR_CHECKPOINT_INCOMPATIBLE " + str(errors))
    del saved, weights
    model.to(args.device)
    criterion.to(args.device)
    return model, criterion, torch.device(args.device)

def apply_strategy(model, arm, vision="frozen"):
    if arm not in ("frozen", "top4", "full"):
        raise ValueError("BERT_STRATEGY")
    model.requires_grad_(True)
    model.lang_backbone.requires_grad_(False)
    model.img_backbone.requires_grad_(False)
    if arm == "top4":
        layers = model.lang_backbone.encoder.layer
        if len(layers) != 12:
            raise RuntimeError("EXPECTED_12_BERT_LAYERS")
        for layer in layers[-4:]:
            layer.requires_grad_(True)
    elif arm == "full":
        model.lang_backbone.requires_grad_(True)
    if vision == "layer4":
        found = False
        for name, parameter in model.img_backbone.named_parameters():
            if ".layer4." in name:
                parameter.requires_grad_(True); found = True
        if not found:
            raise RuntimeError("VISION_LAYER4_MISSING")
    elif vision != "frozen":
        raise ValueError("VISION_STRATEGY")
    train_mode(model)
    groups = {"bert": [], "vision": [], "task": []}
    for name, parameter in model.named_parameters():
        role = "bert" if name.startswith("lang_backbone.") else "vision" if name.startswith("img_backbone.") else "task"
        if parameter.requires_grad:
            groups[role].append((name, parameter))
    return groups

def train_mode(model):
    model.train()
    # Keep the same BERT dropout policy in all primary arms; eval still allows
    # autograd for top4/full. This isolates updates rather than dropout changes.
    model.lang_backbone.eval()
    model.img_backbone.eval()

def frozen_digest(model):
    result = hashlib.sha256()
    count = 0
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            continue
        result.update(name.encode())
        result.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
        count += parameter.numel()
    return dict(sha256=result.hexdigest(), elements=count)

def optimizer(model, groups, cfg):
    packed = []
    manifest = []
    for role, values in groups.items():
        if not values:
            continue
        lr = cfg[{"task":"head_lr", "bert":"bert_lr", "vision":"vision_lr"}[role]]
        packed.append(dict(params=[p for _, p in values], lr=lr, initial_lr=lr, role=role))
        manifest.append(dict(role=role, lr=lr, elements=sum(p.numel() for _,p in values), names=[n for n,_ in values]))
    actual = {id(p) for g in packed for p in g["params"]}
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if actual != expected or sum(len(g["params"]) for g in packed) != len(actual):
        raise RuntimeError("OPTIMIZER_PARAMETER_SET")
    return torch.optim.AdamW(packed, weight_decay=cfg["weight_decay"]), manifest

def loss(criterion, outputs, targets):
    # The original full-resolution Dice sums must use FP32, even when the model
    # forward uses AMP. The original loss equations remain unchanged.
    full = {k:(v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k,v in outputs.items()}
    with torch.autocast("cuda", enabled=False):
        terms = criterion(full, targets)
        total = sum(v*criterion.weight_dict[k] for k,v in terms.items() if k in criterion.weight_dict)
    if not torch.isfinite(total):
        raise RuntimeError("NONFINITE_ORIGINAL_REFTR_LOSS")
    return total, terms
