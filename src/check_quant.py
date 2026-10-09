"""Validate a quantization run from its own log + checkpoint; fail loudly on any sign it silently degraded.

    python src/check_quant.py --method gptq|awq --log QUANT_LOG --ckpt CHECKPOINT_DIR

Checks (any failure -> exit 1 with the reasons; pass -> writes CHECKPOINT_DIR/validation.json):
  all   recipe.json present (quantize.py finished); no log line with a NaN/inf word (\\bnan\\b / \\binf\\b,
        case-insensitive); no "Skipping smooth_layer".
  awq   recipe.json awq_smoothing: smoothed == resolved == expected (3 x decoder layers), skipped == 0;
        recipe max_seq_len == min(512, calibration seqlen) (standard AWQ 128 x 512).
  gptq  the per-module log lines {'process': 'gptq', 'layer': .., 'module': .., 'loss': ..} cover exactly
        7 x decoder layers modules (q,k,v,o,gate,up,down), each with a finite numeric loss (a fallback module
        logs loss "fallback(rtn): ..."), each having seen all n_samples x seqlen calibration tokens
        (recipe max_seq_len == the full calibration seqlen); no
        "fallback quantization" log line; recipe.json records the fallback as disabled (None).
"""

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
NAN_INF = re.compile(r"\b(nan|inf)\b", re.IGNORECASE)


def check(method, log_text, ckpt):
    problems, info = [], {}
    lines = [ANSI.sub("", ln) for ln in log_text.replace("\r", "\n").splitlines()]
    recipe_path = ckpt / "recipe.json"
    if not recipe_path.exists():
        problems.append("no recipe.json (quantization did not finish)")
    bad = [ln.strip()[:200] for ln in lines if NAN_INF.search(ln)]
    if bad:
        problems.append(f"{len(bad)} log line(s) mention NaN/inf, first: {bad[0]}")
    skips = sum("Skipping smooth_layer" in ln for ln in lines)
    if skips:
        problems.append(f"{skips} 'Skipping smooth_layer' warning(s)")
    cfg = json.loads((ckpt / "config.json").read_text()) if (ckpt / "config.json").exists() else {}
    n_layers = cfg.get("num_hidden_layers")
    info["num_hidden_layers"] = n_layers

    if method == "awq" and recipe_path.exists():
        sm = json.loads(recipe_path.read_text())["recipe"].get("awq_smoothing")
        info["awq_smoothing"] = sm
        if not sm:
            problems.append("recipe.json has no awq_smoothing accounting")
        elif not (sm["smoothed"] == sm["resolved"] == sm["expected"] and sm["skipped"] == 0):
            problems.append(f"AWQ smoothing incomplete: {sm}")
        elif n_layers and sm["expected"] != 3 * n_layers:
            problems.append(f"AWQ expected {sm['expected']} != 3 x {n_layers} layers")
        rec = json.loads(recipe_path.read_text())
        want_len = min(512, rec["calibration"]["seqlen"])
        info["max_seq_len"] = rec["recipe"].get("max_seq_len")
        if info["max_seq_len"] != want_len:
            problems.append(f"AWQ max_seq_len {info['max_seq_len']}, expected {want_len}")
    if method == "gptq":
        mods, samples, fallback_mods = {}, {}, []
        for ln in lines:
            if "'process': 'gptq'" not in ln or "{" not in ln:
                continue
            try:
                d = ast.literal_eval(ln[ln.index("{"):ln.rindex("}") + 1])
            except (ValueError, SyntaxError):
                problems.append(f"unparseable GPTQ log line: {ln.strip()[:120]}")
                continue
            key = (int(d["layer"]), d["module"])
            if str(d["loss"]).startswith("fallback"):
                fallback_mods.append(key)
                continue
            mods[key] = float(d["loss"])
            if "samples" in d:
                samples[key] = int(d["samples"])
        nonfinite = [k for k, v in mods.items() if not math.isfinite(v)]
        if fallback_mods:
            problems.append(f"{len(fallback_mods)} GPTQ module(s) used the RTN fallback, e.g. {fallback_mods[:3]}")
        fb_lines = sum("fallback quantization" in ln for ln in lines)
        if fb_lines:
            problems.append(f"{fb_lines} 'fallback quantization' log line(s)")
        if recipe_path.exists():
            rec = json.loads(recipe_path.read_text())
            if rec["recipe"].get("fallback", "missing") is not None:
                problems.append(f"recipe.json fallback is {rec['recipe'].get('fallback', 'missing')!r}, expected None")
            info["max_seq_len"] = rec["recipe"].get("max_seq_len")
            if info["max_seq_len"] != rec["calibration"]["seqlen"]:
                problems.append(f"GPTQ max_seq_len {info['max_seq_len']}, expected the full {rec['calibration']['seqlen']}")
            want = rec["calibration"]["n_samples"] * rec["calibration"]["seqlen"]
            short = {k: v for k, v in samples.items() if v != want}
            info["gptq_samples_per_module"] = sorted(set(samples.values()))
            if not samples or short:
                problems.append(f"{len(short) if samples else 'no'} GPTQ module(s) without all {want} calibration "
                                f"tokens, e.g. {list(short.items())[:3]}")
        info["gptq_modules"] = len(mods)
        info["gptq_max_loss"] = max(mods.values()) if mods else None
        if n_layers is None or len(mods) != 7 * n_layers:
            problems.append(f"GPTQ quantized {len(mods)} modules, expected 7 x {n_layers}")
        if nonfinite:
            problems.append(f"{len(nonfinite)} GPTQ module loss(es) non-finite, e.g. {nonfinite[:3]}")
    return problems, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=("gptq", "awq"))
    p.add_argument("--log", required=True, type=Path)
    p.add_argument("--ckpt", required=True, type=Path)
    args = p.parse_args()
    if not args.log.exists():
        print(f"  !! INVALID {args.method}: no quantization log {args.log}")
        sys.exit(1)
    problems, info = check(args.method, args.log.read_text(errors="replace"), args.ckpt)
    if problems:
        print(f"  !! INVALID {args.method} {args.ckpt.name}: " + " | ".join(problems))
        sys.exit(1)
    (args.ckpt / "validation.json").write_text(json.dumps({"valid": True, "log": str(args.log)} | info, indent=2))
    print(f"  VALID {args.method} {args.ckpt.name}: {info}")


if __name__ == "__main__":
    main()
