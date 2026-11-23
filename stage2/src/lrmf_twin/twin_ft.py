"""Central twin: a fine-tuned LLM is THE predictor; LR / MF are inputs it integrates.

    z(p, j) = w_s . s_pj  +  head( LLM_LoRA( [proj_s(s_pj), proj_u(u_p), proj_v(v_j), tokens(text_pj)] ) )

* s_pj = (logit LR, logit B2) of the cell: the statistical signals enter as a soft token AND a linear skip
  w_s . s initialised at (1, 0), so the twin starts exactly at the LR prediction and every step of training
  moves it toward what the LLM reads in the text and the MF factors (CoLLM / KAR: collaborative signals as
  inputs of the LLM model, not a separate model). `stat_tokens=False` is the ablation without them.
* u_p, v_j: MF factors (CoLLM soft tokens; Kim & Lee person / question embeddings).
* text: demographics, top-k related answers of the same person (T4), the question and its target answers.
* Training episodes mimic the regime (DropoutNet): the regime generator is applied to the TRAINING cells of
  outer fold 0; the twin learns the inner held-out cells from the inner training cells only (evidence, MF
  factors, LR / B2 logits fitted on the inner training cells). 10% of the episode persons are validation.
* Learned on validation log-loss: number of steps (early stopping, patience), calibration (Platt).
  Stability (v0.4, the 14B runs diverged): fp32 master weights for models up to `max_fp32_b` billion
  parameters (4-bit NF4 above), fp16 autocast, gradient accumulation (effective batch = batch * accum),
  linear warmup then linear decay, separate learning rates for LoRA and for the heads, non-finite steps are
  skipped, a wall-clock limit per regime (`max_minutes`, best checkpoint kept).
* Isolation (v0.4, the runs ran out of GPU memory at the second regime): `train_in_subprocess` runs each
  fine-tune in its own Python process, so the GPU is always released when it ends, even after an error.

`model="tiny-random"` builds a random 2-layer Qwen2 with a byte tokenizer (tests, CPU dry runs; not an LLM).
"""

from __future__ import annotations

import math
import os
import pickle
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from lrmf_twin.data.twin2k import SurveyData
from lrmf_twin.features import answer_features, centred_demographics
from lrmf_twin.regimes import make_folds
from lrmf_twin.t4_retrieval import evidence_lines, normalise, retrieve, short_question
from lrmf_twin.tuning import fit_b2, fit_lr


@dataclass
class FTConfig:
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    quant: str = "auto"             # auto: fp32 master weights up to max_fp32_b, 4-bit NF4 above (CUDA only)
    max_fp32_b: float = 3.5
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lr: float = 1e-4                # LoRA
    lr_head: float = 3e-4           # projections + head + skip
    warmup_frac: float = 0.03
    batch_size: int = 16            # micro batch
    accum: int = 2                  # effective batch = batch_size * accum
    max_steps: int = 1000           # optimizer steps
    eval_every: int = 25           # v0.6: 100 steps took 75 min on a T4 (7B); evaluate often
    patience: int = 4
    max_minutes: float = 18.0       # wall-clock limit of the training loop
    max_len: int = 192
    n_train: int = 16000
    n_val: int = 1500
    n_eval: int = 2000
    soft_tokens: bool = True
    stat_tokens: bool = True
    top_k: int = 5
    seed: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


# -- text -----------------------------------------------------------------------------------------------------
def build_text(data: SurveyData, p: int, j: int, evidence: list[int]) -> str:
    item = data.items[j]
    lines = [f"Respondent: {data.demo_text[p]}"]
    if evidence:
        lines.append("Their answers to related questions:")
        lines += evidence_lines(data, p, evidence)
    lines.append(f"Question: {short_question(data, j, stem_chars=300)}")
    opts = "; ".join(o if len(o) <= 80 else o[:80] + "..." for o in item.options)
    target = " or ".join(item.positive_labels())
    lines.append(f"Options: {opts}")
    lines.append(f"Does this respondent answer: {target[:200]}? Answer:")
    return "\n".join(lines)


# -- model ----------------------------------------------------------------------------------------------------
def _size_b(name: str) -> float:
    import re
    m = re.search(r"(\d+(?:\.\d+)?)b", name.lower().replace("2.5", "").replace("qwen2", "qwen"))
    return float(m.group(1)) if m else 0.0


def _tiny_backbone():
    from transformers import ByT5Tokenizer, Qwen2Config, Qwen2Model
    tok = ByT5Tokenizer()
    cfg = Qwen2Config(vocab_size=tok.vocab_size + 10, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=2048)
    torch.manual_seed(0)
    return tok, Qwen2Model(cfg)


def load_backbone(cfg: FTConfig):
    """Tokenizer + LoRA-wrapped backbone (no LM head); returns (tok, model, quantized)."""
    from peft import LoraConfig, get_peft_model
    cuda = torch.cuda.is_available()
    if cfg.model == "tiny-random":
        tok, model = _tiny_backbone()
        quant = False
    else:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg.model)
        quant = cuda and (cfg.quant == "4bit" or (cfg.quant == "auto" and _size_b(cfg.model) > cfg.max_fp32_b))
        kw = {}
        if quant:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16,
                                                           bnb_4bit_use_double_quant=True)
            kw["device_map"] = {"": 0}
        else:
            kw["torch_dtype"] = torch.float32                 # fp32 master weights, fp16 autocast
        model = AutoModel.from_pretrained(cfg.model, **kw)
        if quant:
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        elif cuda:
            model = model.to("cuda")
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
    tok.padding_side = "right"
    tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules="all-linear", bias="none")
    return tok, get_peft_model(model, lora), quant


class TwinModel(torch.nn.Module):
    def __init__(self, backbone, hidden: int, rank: int, soft: bool, stats: bool):
        super().__init__()
        self.backbone = backbone
        self.soft = soft and rank > 0
        self.stats = stats
        if self.soft:
            self.proj_u = torch.nn.Linear(rank, hidden)
            self.proj_v = torch.nn.Linear(rank, hidden)
        if self.stats:
            self.proj_s = torch.nn.Linear(2, hidden)
            self.skip = torch.nn.Linear(2, 1)
            with torch.no_grad():                          # start at the LR prediction
                self.skip.weight.copy_(torch.tensor([[1.0, 0.0]]))
                self.skip.bias.zero_()
        self.norm = torch.nn.LayerNorm(hidden)            # v0.6: raw LLM hidden states are O(100): unstable head
        self.head = torch.nn.Linear(hidden, 1)
        with torch.no_grad():                              # the LLM part starts at 0 and has to earn its weight
            self.head.weight.zero_()
            self.head.bias.zero_()

    def heads(self):
        return [m for m in (getattr(self, n, None) for n in ("proj_u", "proj_v", "proj_s", "skip", "norm", "head"))
                if m is not None]

    def forward(self, input_ids, attention_mask, u=None, v=None, s=None):
        emb = self.backbone.get_input_embeddings()(input_ids)
        mask = attention_mask
        extra = []
        if self.stats:
            extra.append(self.proj_s(s))
        if self.soft:
            extra += [self.proj_u(u), self.proj_v(v)]
        if extra:
            tok = torch.stack(extra, dim=1).to(emb.dtype)
            emb = torch.cat([tok, emb], dim=1)
            mask = torch.cat([torch.ones(mask.shape[0], len(extra), dtype=mask.dtype, device=mask.device), mask], 1)
        out = self.backbone(inputs_embeds=emb, attention_mask=mask)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        last = mask.sum(1) - 1
        h = hidden[torch.arange(hidden.shape[0], device=hidden.device), last].float()
        z = self.head(self.norm(h)).squeeze(-1)
        if self.stats:
            z = z + self.skip(s.float()).squeeze(-1)
        return z


# -- episodes -------------------------------------------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).astype(np.float32)


def _examples(data, cells, train_mask, En, U, V, S, top_k):
    out = []
    for i, (p, j) in enumerate(cells):
        ev = retrieve(int(p), int(j), train_mask, En, k=top_k)
        out.append({"p": int(p), "j": int(j), "y": float(data.Y[p, j]), "text": build_text(data, int(p), int(j), ev),
                    "u": U[p].astype(np.float32), "v": V[j].astype(np.float32), "s": S[i].astype(np.float32)})
    return out


def _sample(mask: np.ndarray, n: int, rng) -> np.ndarray:
    cells = np.argwhere(mask)
    if len(cells) > n:
        cells = cells[rng.choice(len(cells), n, replace=False)]
    return cells


def build_episodes(data: SurveyData, E: np.ndarray, regime: str, ctx: dict, tuned: dict, base_cfg, cfg: FTConfig,
                   n_sparse: int, n_known: int, k_cold: int, seed: int, log=print) -> dict:
    from lrmf_twin import baselines
    from lrmf_twin.t1_base import logits_from
    rng = np.random.default_rng(seed + 17)
    En = normalise(E)
    Xd = centred_demographics(data.X_demo)
    inner = make_folds(ctx["train"], regime, n_folds=5, seed=seed + 211, n_sparse=max(20, n_sparse),
                       n_known=n_known, k_cold=k_cold, wave=data.wave)[0]
    A = answer_features(data, inner.train)
    lr = fit_lr(data.Y, inner.train, Xd, A, tuned["lr_C"], base_cfg)
    z_lr = lr.logits()
    if regime == "R2":            # the LR baseline of new questions is the text LR, inside the episodes too
        z_lr = _logit(np.nan_to_num(baselines.text_lr(data.Y, inner.train, inner.test, Xd, E, A,
                                                      C=tuned.get("text_lr_C", 0.005), seed=seed), nan=0.5))
    b2 = fit_b2(data.Y, inner.train, Xd, A, tuned["lr_C"], tuned["mf"], base_cfg, lr)
    comp = b2.components()
    b2.release()
    if b2 is not lr:
        lr.release()
    z_b2 = logits_from(comp)
    cells = _sample(inner.test, cfg.n_train + cfg.n_val, rng)
    S = np.column_stack([z_lr[cells[:, 0], cells[:, 1]], z_b2[cells[:, 0], cells[:, 1]]])
    persons = np.unique(cells[:, 0])
    val_p = set(rng.choice(persons, max(1, int(round(0.1 * persons.size))), replace=False).tolist())
    is_val = np.array([p in val_p for p in cells[:, 0]])
    train_ex = _examples(data, cells[~is_val], inner.train, En, comp["U"], comp["V"], S[~is_val], cfg.top_k)
    val_ex = _examples(data, cells[is_val], inner.train, En, comp["U"], comp["V"], S[is_val], cfg.top_k)
    eval_cells = _sample(ctx["test"], cfg.n_eval, rng)
    S_eval = np.column_stack([_logit(ctx["preds"]["LR"][eval_cells[:, 0], eval_cells[:, 1]]),
                              _logit(ctx["preds"]["B2 LR+MF (T1)"][eval_cells[:, 0], eval_cells[:, 1]])])
    eval_ex = _examples(data, eval_cells, ctx["train"], En, ctx["U"], ctx["V"], S_eval, cfg.top_k)
    log(f"    twin-FT {regime}: {len(train_ex)} training / {len(val_ex)} validation episodes "
        f"(inner {regime} split of fold-0 training cells), {len(eval_ex)} evaluation cells (fold-0 test)")
    return {"train": train_ex, "val": val_ex, "eval": eval_ex, "rank": comp["V"].shape[1], "eval_cells": eval_cells}


# -- training -------------------------------------------------------------------------------------------------
def _batches(examples, size, rng=None):
    order = np.arange(len(examples)) if rng is None else rng.permutation(len(examples))
    for s in range(0, len(order), size):
        yield [examples[i] for i in order[s:s + size]]


def _encode(tok, batch, max_len, device):
    enc = tok([b["text"] for b in batch], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    stack = lambda k: torch.as_tensor(np.stack([b[k] for b in batch]), device=device)  # noqa: E731
    u = stack("u") if batch[0]["u"].size else None
    v = stack("v") if batch[0]["v"].size else None
    y = torch.as_tensor([b["y"] for b in batch], dtype=torch.float32, device=device)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device), u, v, stack("s"), y


@torch.no_grad()
def _predict(model, tok, examples, cfg, device):
    model.eval()
    out = []
    for batch in _batches(examples, cfg.batch_size * 2):
        ids, mask, u, v, s, _ = _encode(tok, batch, cfg.max_len, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(ids, mask, u, v, s).float().cpu().numpy())
    model.train()
    z = np.concatenate(out) if out else np.zeros(0)
    return np.nan_to_num(z, nan=0.0, posinf=30.0, neginf=-30.0)


def _ll(y, z):
    z = np.clip(z, -30, 30)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def _cross_checked_platt(zv, y, best_step, fit_platt):
    """Platt only if it helps on held-out validation halves (v0.6: an in-sample Platt made the step-0 twin,
    i.e. LR itself, worse than LR on the test cells of R4/R5 -> negative Shapley shares)."""
    ident = np.array([0.0, 1.0])
    if best_step == 0 or len(zv) < 200:
        return ident
    half = np.arange(len(zv)) % 2 == 0
    gain = 0.0
    for a, b in ((half, ~half), (~half, half)):
        w = fit_platt(1 / (1 + np.exp(-zv[a])), y[a])
        gain += _ll(y[b], zv[b]) - _ll(y[b], w[0] + w[1] * zv[b])
    return fit_platt(1 / (1 + np.exp(-zv)), y) if gain > 0 else ident


def train_twin(episodes: dict, cfg: FTConfig, log=print) -> dict:
    from lrmf_twin.combine import fit_platt
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    tok, backbone, quant = load_backbone(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden = backbone.get_input_embeddings().weight.shape[1]
    model = TwinModel(backbone, hidden, episodes["rank"], cfg.soft_tokens, cfg.stat_tokens)
    for mod in model.heads():
        mod.to(device)
    head_params = [p for m in model.heads() for p in m.parameters()]
    head_ids = {id(p) for p in head_params}
    lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": cfg.lr}, {"params": head_params, "lr": cfg.lr_head}],
                            weight_decay=0.0)
    warm = max(1, int(cfg.warmup_frac * cfg.max_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.1, 1.0 - max(0, s - warm) / max(1, cfg.max_steps - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    y_val = np.array([e["y"] for e in episodes["val"]])
    z0 = _predict(model, tok, episodes["val"], cfg, device)
    best = {"ll": _ll(y_val, z0) if len(z0) else math.inf, "step": 0,
            "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                      if any(t in k for t in ("lora_", "proj_", "skip", "norm", "head"))}}
    log(f"      step 0 (= LR / skip only): validation log-loss {best['ll']:.4f}")
    curve = [{"step": 0, "val_logloss": best["ll"]}]
    bad, step, micro, skipped, reason = 0, 0, 0, 0, "max_steps"
    model.train()
    opt.zero_grad(set_to_none=True)
    while step < cfg.max_steps and bad < cfg.patience:
        for batch in _batches(episodes["train"], cfg.batch_size, rng):
            ids, mask, u, v, s, y = _encode(tok, batch, cfg.max_len, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                z = model(ids, mask, u, v, s)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z.float(), y) / cfg.accum
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                micro = 0
                continue
            scaler.scale(loss).backward()
            micro += 1
            if micro < cfg.accum:
                continue
            micro = 0
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % cfg.eval_every == 0 or step >= cfg.max_steps:
                zv = _predict(model, tok, episodes["val"], cfg, device)
                ll = _ll(y_val, zv)
                curve.append({"step": step, "val_logloss": ll, "train_loss": float(loss.detach()) * cfg.accum})
                log(f"      step {step}: train loss {float(loss.detach()) * cfg.accum:.4f}, validation log-loss "
                    f"{ll:.4f} ({(time.time() - t0) / 60:.1f} min)")
                if ll < best["ll"] - 1e-4:
                    best = {"ll": ll, "step": step,
                            "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                                      if any(t in k for t in ("lora_", "proj_", "skip", "norm", "head"))}}
                    bad = 0
                else:
                    bad += 1
                    if bad >= cfg.patience:
                        reason = "early stopping"
            if (time.time() - t0) / 60 > cfg.max_minutes:
                reason = "time limit"
                bad = cfg.patience
            if step >= cfg.max_steps or bad >= cfg.patience:
                break
    model.load_state_dict(best["state"], strict=False)
    zv = _predict(model, tok, episodes["val"], cfg, device)
    platt = _cross_checked_platt(zv, y_val, best["step"], fit_platt)
    evals = episodes["eval"]
    if isinstance(evals, dict):                         # twin study: one evaluation set per memory size
        z_eval = {k: platt[0] + platt[1] * _predict(model, tok, ex, cfg, device) for k, ex in evals.items()}
    else:
        z_eval = platt[0] + platt[1] * _predict(model, tok, evals, cfg, device)
    if episodes.get("save_path"):                       # persistent twin: LoRA + heads + calibration
        Path(episodes["save_path"]).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": best["state"], "platt": [float(platt[0]), float(platt[1])], "rank": episodes["rank"],
                    "cfg": cfg.as_dict()}, episodes["save_path"])
    return {"z_eval": z_eval, "best_step": best["step"], "best_val_logloss": best["ll"],
            "val_logloss_at_lr": curve[0]["val_logloss"], "curve": curve, "stop": reason,
            "skipped_steps": skipped, "platt": [float(platt[0]), float(platt[1])],
            "seconds": time.time() - t0, "quantized": quant}


# -- persistent engine ---------------------------------------------------------------------------------------
class TwinEngine:
    """The fine-tuned twin reloaded from `save_path` (twin study): answers PersonTwin queries without retraining."""

    def __init__(self, path: Path, model: str | None = None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = FTConfig(**{**ck["cfg"], **({"model": model} if model else {})})
        self.cfg, self.platt = cfg, ck["platt"]
        tok, backbone, _ = load_backbone(cfg)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        hidden = backbone.get_input_embeddings().weight.shape[1]
        self.model = TwinModel(backbone, hidden, ck["rank"], cfg.soft_tokens, cfg.stat_tokens)
        for mod in self.model.heads():
            mod.to(self.device)
        self.model.load_state_dict(ck["state"], strict=False)
        self.tok = tok

    def predict(self, examples: list[dict]) -> np.ndarray:
        z = self.platt[0] + self.platt[1] * _predict(self.model, self.tok, examples, self.cfg, self.device)
        return 1.0 / (1.0 + np.exp(-z))


# -- isolation ------------------------------------------------------------------------------------------------
def train_in_subprocess(episodes: dict, cfg: FTConfig, workdir: Path, log=print) -> dict | None:
    """Fine-tune in a fresh Python process (the GPU is released when it exits, even after an error)."""
    workdir.mkdir(parents=True, exist_ok=True)
    src, dst = workdir / "episodes.pkl", workdir / "fit.pkl"
    dst.unlink(missing_ok=True)
    with open(src, "wb") as fh:
        pickle.dump({"episodes": episodes, "cfg": cfg.as_dict()}, fh)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    proc = subprocess.Popen([sys.executable, "-m", "lrmf_twin.twin_ft", "--worker", str(src), str(dst)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in proc.stdout:
        if "Loading weights" in line or "LOAD REPORT" in line:
            continue
        log(line.rstrip("\n"))
    proc.wait()
    src.unlink(missing_ok=True)
    if proc.returncode != 0 or not dst.exists():
        log(f"    twin-FT: tien trinh con loi (ma {proc.returncode}); che do nay de trong, cac che do khac van chay")
        return None
    with open(dst, "rb") as fh:
        fit = pickle.load(fh)
    dst.unlink(missing_ok=True)
    return fit


def run_twin_ft(data: SurveyData, E: np.ndarray, regime: str, ctx: dict, tuned: dict, base_cfg, cfg: FTConfig,
                n_sparse: int, n_known: int, k_cold: int, seed: int, log=print, workdir: Path | None = None) -> dict | None:
    episodes = build_episodes(data, E, regime, ctx, tuned, base_cfg, cfg, n_sparse, n_known, k_cold, seed, log)
    if workdir is None:
        fit = train_twin(episodes, cfg, log)
    else:
        fit = train_in_subprocess({k: v for k, v in episodes.items() if k != "eval_cells"}, cfg, workdir, log)
    if fit is None:
        return None
    rows = []
    for (p, j), z in zip(episodes["eval_cells"], fit["z_eval"]):
        rows.append({"regime": regime, "person": int(p), "pid": int(data.pids[p]), "item": int(j),
                     "y": float(data.Y[p, j]), "z_twin": float(z),
                     **{f"p_{m}": float(ctx["preds"][m][p, j]) for m in ctx["preds"]}})
    log(f"    twin-FT {regime}: best step {fit['best_step']} ({fit['stop']}), validation log-loss "
        f"{fit['val_logloss_at_lr']:.4f} (LR) -> {fit['best_val_logloss']:.4f}, {fit['seconds']:.0f}s"
        f"{' (4-bit)' if fit['quantized'] else ''}")
    return {"rows": rows, "fit": {k: v for k, v in fit.items() if k != "z_eval"}, "config": cfg.as_dict()}


def _worker(src: str, dst: str) -> None:
    with open(src, "rb") as fh:
        job = pickle.load(fh)
    fit = train_twin(job["episodes"], FTConfig(**job["cfg"]), log=lambda m: print(m, flush=True))
    with open(dst, "wb") as fh:
        pickle.dump(fit, fh)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _worker(sys.argv[2], sys.argv[3])
