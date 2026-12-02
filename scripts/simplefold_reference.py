#!/usr/bin/env python3
"""SimpleFold reference oracle + weight converter for the TensorScript v2 folding demo.

Runs Apple's official PyTorch SimpleFold (https://github.com/apple/ml-simplefold) on CPU and
writes everything the WebGPU port needs:

  convert   SimpleFold checkpoint + ESM2-3B -> fp16 safetensors, plus the per-residue
            reference-conformer table (demo/public/fold/residues.json).
  dump      Ground-truth tensors for one sequence (features, ESM layers, every intermediate
            activation of one forward pass, and a fixed-noise sampler trajectory) used by
            tests/fold_reference.test.ts.

Setup (one time, ~7 GB of downloads):
  SF=.cache/simplefold-ref && mkdir -p $SF && cd $SF
  git clone --depth 1 https://github.com/apple/ml-simplefold.git
  uv venv --python 3.10 venv && . venv/bin/activate
  uv pip install -e ./ml-simplefold torch safetensors numpy git+https://github.com/facebookresearch/esm.git
  curl -LO https://ml-site.cdn-apple.com/models/simplefold/simplefold_100M.ckpt
  curl -LO https://huggingface.co/boltz-community/boltz-1/resolve/main/ccd.pkl
  # ESM2-3B is fetched into $SF/hub/checkpoints on first use.

Usage:
  python scripts/simplefold_reference.py --ref-dir .cache/simplefold-ref --out-dir .cache/models/simplefold convert
  python scripts/simplefold_reference.py --ref-dir ... --out-dir ... dump --name trpcage --seq NLYIQWLKDGGPSSGRPPPS
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

MODEL = "simplefold_100M"
COORD_SCALE = 16.0
REF_SCALE = 5.0


def setup_paths(ref_dir: Path) -> Path:
    src = ref_dir / "ml-simplefold" / "src" / "simplefold"
    if not src.exists():
        sys.exit(f"missing {src}; see the setup notes at the top of this script")
    sys.path.insert(0, str(src))
    os.environ.setdefault("TORCH_HOME", str(ref_dir))
    os.chdir(src)  # the reference code loads configs relative to its own source dir
    return src


def round_fp16_(model: torch.nn.Module) -> None:
    """Round every parameter through fp16 so the oracle uses exactly the weights the browser gets."""
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.half().float())


def load_fold_model(ref_dir: Path, fp16_weights: bool):
    import hydra
    import omegaconf

    cfg = omegaconf.OmegaConf.load(f"configs/model/architecture/foldingdit_{MODEL[11:]}.yaml")
    model = hydra.utils.instantiate(cfg)
    ckpt = torch.load(ref_dir / f"{MODEL}.ckpt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt, strict=True)
    model.eval()
    if fp16_weights:
        round_fp16_(model)
    return model, ckpt


def load_esm():
    import esm

    model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
    return model.eval(), alphabet


def featurize(ref_dir: Path, work: Path, seq: str, esm_model, esm_dict):
    """Official FASTA -> Boltz features -> SimpleFold batch (B=1)."""
    from boltz_data_pipeline.feature.featurizer import BoltzFeaturizer
    from boltz_data_pipeline.tokenize.boltz_protein import BoltzTokenizer
    from processor.protein_processor import ProteinDataProcessor
    from utils.datamodule_utils import process_one_inference_structure
    from utils.esm_utils import _af2_to_esm
    from utils.fasta_utils import process_fastas

    work.mkdir(parents=True, exist_ok=True)
    fasta = work / "input.fasta"
    fasta.write_text(f">A|Protein\n{seq}\n")
    process_fastas(data=[fasta], out_dir=work, ccd_path=ref_dir / "ccd.pkl")
    processor = ProteinDataProcessor(
        device="cpu", scale=COORD_SCALE, ref_scale=REF_SCALE, multiplicity=1, inference_multiplicity=1, backend="torch"
    )
    batch, _structure, _record = process_one_inference_structure(
        work / "structures" / "input.npz",
        work / "records" / "input.json",
        BoltzTokenizer(),
        BoltzFeaturizer(),
        processor,
        esm_model,
        esm_dict,
        _af2_to_esm(esm_dict) if esm_dict is not None else None,
    )
    return batch


def log_timesteps(num_steps: int, t_start: float = 1e-4) -> torch.Tensor:
    t = 1.0 - torch.logspace(-2, 0, num_steps + 1).flip(0)
    t = t - torch.min(t)
    t = t / torch.max(t)
    return t.clamp(min=t_start, max=1.0)


def em_step(model, y, t, t_next, eps, batch, tau: float, w_cutoff: float = 0.99):
    """One Euler-Maruyama step, identical math to model/torch/sampler.py with caller-supplied noise."""
    from model.flow import LinearPath

    flow = LinearPath()
    mask = batch["atom_pad_mask"]
    y = y - (y * mask[:, :, None]).sum(1, keepdim=True) / mask[:, :, None].sum(1, keepdim=True)
    v = model(noised_pos=y, t=t.repeat(y.shape[0]), feats=batch)["predict_velocity"]
    score = flow.compute_score_from_velocity(v, y, t)
    w = (1.0 - t) / (t + 0.01)
    if t >= w_cutoff:
        w = torch.zeros(())
    dt = t_next - t
    mean_y = y + (v + w * score) * dt
    return mean_y + torch.sqrt(2.0 * dt * w * tau) * eps, y, v


# --------------------------------------------------------------------------------------------
# convert
# --------------------------------------------------------------------------------------------

AA20 = "ARNDCQEGHILKMFPSTWYV"


def cmd_convert(args) -> None:
    from safetensors.torch import save_file

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Folding model -> fp16
    _, ckpt = load_fold_model(args.ref_dir, fp16_weights=False)
    fold = {k: v.half().contiguous() for k, v in ckpt.items() if k != "esm_s_proj.null_token"}
    save_file(fold, str(out / f"{MODEL}.fp16.safetensors"), metadata={"source": f"apple/ml-simplefold {MODEL}", "license": "Apple Machine Learning Research Model License"})
    print(f"wrote {MODEL}.fp16.safetensors ({sum(v.numel() for v in fold.values()) / 1e6:.1f}M params)")

    # 2. Per-residue reference conformer table (everything the featurizer derives from the CCD)
    batch = featurize(args.ref_dir, Path(args.ref_dir) / "work_residues", AA20, None, None)
    tok = batch["atom_to_token_idx"][0].numpy()
    pad = batch["atom_pad_mask"][0].numpy()
    elem = batch["ref_element"][0].argmax(-1).numpy()
    chars = batch["ref_atom_name_chars"][0].argmax(-1).numpy()
    charge = batch["ref_charge"][0].numpy()
    ref_pos = (batch["ref_pos"][0] * REF_SCALE).numpy()  # back to Angstrom
    res_type = batch["res_type"][0].argmax(-1).numpy()
    residues = {}
    for i, aa in enumerate(AA20):
        idx = np.where((tok == i) & (pad > 0))[0]
        residues[aa] = {
            "resType": int(res_type[i]),
            "atoms": [
                {
                    "name": "".join(chr(int(c) + 32) for c in chars[j] if c != 0),
                    "element": int(elem[j]),
                    "charge": float(charge[j]),
                    # Full f32 precision: positions feed 2^12-frequency Fourier features,
                    # so rounding to 1e-4 A would shift the top bands by ~0.1 rad.
                    "pos": [float(np.float32(x)) for x in ref_pos[j]],
                }
                for j in idx
            ],
        }
    table = {
        "note": "Boltz/CCD reference conformers (Angstrom) for the 20 standard residues, heavy atoms only.",
        "refScale": REF_SCALE,
        "coordScale": COORD_SCALE,
        "residues": residues,
    }
    res_path = Path(args.repo_root) / "demo" / "public" / "fold" / "residues.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(table))
    print(f"wrote {res_path} ({sum(len(r['atoms']) for r in residues.values())} atoms)")

    # 3. ESM2-3B -> fp16 (the official checkpoint already stores fp16-representable values)
    if not args.skip_esm:
        esm_model, alphabet = load_esm()
        sd = esm_model.state_dict()
        keep = {
            k: v.half().contiguous()
            for k, v in sd.items()
            if k.startswith(("embed_tokens.", "layers.", "emb_layer_norm_after.")) and "rot_emb" not in k
        }
        lossless = all(torch.equal(sd[k].half().float(), sd[k]) for k in list(keep)[:40])
        save_file(keep, str(out / "esm2_t36_3B.fp16.safetensors"), metadata={"source": "facebookresearch/esm esm2_t36_3B_UR50D", "license": "MIT", "vocab": json.dumps(alphabet.all_toks)})
        print(f"wrote esm2_t36_3B.fp16.safetensors ({sum(v.numel() for v in keep.values()) / 1e9:.2f}B params, fp16 lossless={lossless})")


# --------------------------------------------------------------------------------------------
# dump
# --------------------------------------------------------------------------------------------


def esm_all_layers(esm_model, alphabet, seq: str) -> torch.Tensor:
    """[L, 37, 2560] exactly as utils/esm_utils.compute_language_model_representations (single chain)."""
    toks = torch.tensor([[alphabet.cls_idx] + [alphabet.get_idx(a) for a in seq] + [alphabet.eos_idx]])
    with torch.no_grad():
        res = esm_model(toks, repr_layers=range(esm_model.num_layers + 1), need_head_weights=False)
    s = torch.stack([v for _, v in sorted(res["representations"].items())], dim=2)
    return s[0, 1:-1]


def cmd_dump(args) -> None:
    from safetensors.torch import save_file

    out = Path(args.out_dir) / "ref"
    out.mkdir(parents=True, exist_ok=True)
    seq = args.seq.upper()
    torch.manual_seed(args.seed)

    esm_model, alphabet = load_esm()
    batch = featurize(args.ref_dir, Path(args.ref_dir) / "work_dump", seq, esm_model, alphabet)
    esm_s = batch["esm_s"][0]  # [M, 37, 2560]
    assert torch.allclose(esm_s, esm_all_layers(esm_model, alphabet, seq), atol=1e-4)
    del esm_model

    model, _ = load_fold_model(args.ref_dir, fp16_weights=True)
    N = batch["ref_pos"].shape[1]
    M = batch["mol_type"].shape[1]
    d: dict[str, torch.Tensor] = {}

    # Features
    d["feat.ref_pos"] = batch["ref_pos"][0]
    d["feat.ref_charge"] = batch["ref_charge"][0].float()
    d["feat.atom_pad_mask"] = batch["atom_pad_mask"][0]
    d["feat.ref_element"] = batch["ref_element"][0].argmax(-1).int()
    d["feat.ref_atom_name_chars"] = batch["ref_atom_name_chars"][0].argmax(-1).int()
    d["feat.atom_to_token_idx"] = batch["atom_to_token_idx"][0].int()
    d["feat.atom_to_token_valid"] = batch["atom_to_token"][0].sum(-1).float()
    d["feat.ref_space_uid"] = batch["ref_space_uid"][0].int()
    d["feat.residue_index"] = batch["residue_index"][0].int()
    d["feat.res_type"] = batch["res_type"][0].argmax(-1).int()
    for k in ("entity_id", "asym_id", "sym_id", "mol_type"):
        assert int(batch[k].abs().sum()) == 0, f"{k} expected all-zero for a single protein chain"

    # ESM
    d["esm.layers"] = esm_s.permute(1, 0, 2).contiguous()  # [37, M, 2560]
    d["esm.combined"] = (model.esm_s_combine.softmax(0).unsqueeze(0) @ esm_s).squeeze(1)  # [M, 2560]

    # One forward pass with every intermediate captured
    t = torch.tensor([args.t])
    noise = torch.randn(1, N, 3)
    mask = batch["atom_pad_mask"]
    y0 = noise - (noise * mask[:, :, None]).sum(1, keepdim=True) / mask.sum()
    acts: dict[str, torch.Tensor] = {}

    def hook(name):
        def fn(_m, _i, o):
            acts[name] = (o[0] if isinstance(o, tuple) else o).detach()[0]
        return fn

    hooks = [
        model.time_embedder.register_forward_hook(hook("time_emb")),
        model.atom_feat_proj.register_forward_hook(hook("atom_feat")),
        model.atom_pos_proj.register_forward_hook(hook("atom_coord")),
        model.atom_in_proj.register_forward_hook(hook("atom_in")),
        model.context2atom_proj.register_forward_hook(hook("enc_in")),
        model.atom_encoder_transformer.register_forward_hook(hook("enc_out")),
        model.atom2latent_proj.register_forward_hook(hook("atom_latent")),
        model.esm_s_proj.register_forward_hook(hook("esm_emb")),
        model.esm_cat_proj.register_forward_hook(hook("trunk_in")),
        model.latent2atom_proj.register_forward_hook(hook("dec_in")),
        model.atom_decoder_transformer.register_forward_hook(hook("dec_out")),
        model.atom_encoder_transformer.blocks[0].attn.register_forward_hook(hook("enc_attn")),
        model.trunk.blocks[0].attn.register_forward_hook(hook("trunk0_attn")),
        model.trunk.blocks[0].mlp.register_forward_hook(hook("trunk0_mlp")),
    ]
    for i, blk in enumerate(model.trunk.blocks):
        hooks.append(blk.register_forward_hook(hook(f"trunk{i}")))
    with torch.no_grad():
        res = model(noised_pos=y0, t=t, feats=batch)
    for h in hooks:
        h.remove()
    d["fwd.t"] = t
    d["fwd.noised_pos"] = y0[0]
    d["fwd.velocity"] = res["predict_velocity"][0]
    d["fwd.latent"] = res["latent"][0]
    for k, v in acts.items():
        d[f"fwd.{k}"] = v.reshape(-1, v.shape[-1]) if v.dim() > 1 else v.reshape(1, -1)

    # Trunk block-0 attention probabilities (head-averaged) for the internals viewer test
    with torch.no_grad():
        blk = model.trunk.blocks[0]
        c = model.time_embedder(t) + model.length_embedder(torch.log(torch.tensor([[float(M)]])))
        mod = blk.adaLN_modulation(c).chunk(6, dim=1)
        x = blk.norm1(acts["trunk_in"][None]) * (1 + mod[1].unsqueeze(1)) + mod[0].unsqueeze(1)
        a = blk.attn
        qkv = a.qkv(x).reshape(1, M, 3, a.num_heads, -1).permute(2, 0, 3, 1, 4)
        pos = torch.cat([batch[k].unsqueeze(-1).float() for k in ("residue_index", "entity_id", "asym_id", "sym_id")], -1)
        q, k = a.pos_embedder(qkv[0], qkv[1], pos)
        q, k = a.q_norm(q), a.k_norm(k)
        probs = ((q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])).softmax(-1)
        d["fwd.trunk0_attn_probs"] = probs[0].mean(0)  # [M, M]
        d["fwd.c_emb"] = c

    # Fixed-noise sampler trajectory
    steps = log_timesteps(args.steps)
    eps_all = torch.randn(args.steps, 1, N, 3)
    y = torch.randn(1, N, 3)
    d["traj.init"] = y[0].clone()
    d["traj.eps"] = eps_all[:, 0].contiguous()
    d["traj.timesteps"] = steps
    ys = []
    with torch.no_grad():
        for i in range(args.steps):
            y, _, _ = em_step(model, y, steps[i], steps[i + 1], eps_all[i], batch, args.tau)
            ys.append(y[0].clone())
    d["traj.y"] = torch.stack(ys)
    final = y - (y * mask[:, :, None]).sum(1, keepdim=True) / mask.sum()
    d["traj.final_angstrom"] = final[0] * COORD_SCALE

    d = {k: (v.float() if v.dtype in (torch.float64, torch.float16) else v).contiguous().clone() for k, v in d.items()}
    save_file(d, str(out / f"{args.name}.safetensors"), metadata={"seq": seq, "tau": str(args.tau), "steps": str(args.steps), "t": str(args.t)})
    ca = [j for j in range(N) if mask[0, j] > 0 and d["feat.ref_atom_name_chars"][j].tolist() == [ord("C") - 32, ord("A") - 32, 0, 0]]
    dist = (final[0, ca[1:]] - final[0, ca[:-1]]).norm(dim=-1) * COORD_SCALE
    print(f"wrote ref/{args.name}.safetensors  M={M} N={N}  |v|={res['predict_velocity'].norm():.4f}  CA-CA mean={dist.mean():.3f}A (ideal 3.80)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref-dir", type=Path, required=True, help="dir holding ml-simplefold/, simplefold_100M.ckpt, ccd.pkl")
    p.add_argument("--out-dir", type=Path, required=True, help="model cache dir served at /models/simplefold")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert")
    c.add_argument("--skip-esm", action="store_true")
    c.set_defaults(fn=cmd_convert)

    dmp = sub.add_parser("dump")
    dmp.add_argument("--name", required=True)
    dmp.add_argument("--seq", required=True)
    dmp.add_argument("--steps", type=int, default=20)
    dmp.add_argument("--tau", type=float, default=0.01)
    dmp.add_argument("--t", type=float, default=0.5)
    dmp.add_argument("--seed", type=int, default=0)
    dmp.set_defaults(fn=cmd_dump)

    args = p.parse_args()
    args.ref_dir = args.ref_dir.resolve()
    args.out_dir = args.out_dir.resolve()
    args.repo_root = Path(__file__).resolve().parent.parent
    setup_paths(args.ref_dir)
    args.fn(args)


if __name__ == "__main__":
    main()
