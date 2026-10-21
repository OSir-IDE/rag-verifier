"""
Run the arms of PREREGISTRATION_EVAL.md §5 on an items.jsonl.

    python tools/run_eval.py data/holdout/items.jsonl --out data/holdout --arms A3 A4
    python tools/run_eval.py data/holdout/items.jsonl --out data/holdout --arms A1 A2 --gpu-ok

Results go to <out>/results/<arm>.jsonl (raw A2 outputs included),
with <out>/ranking.jsonl and <out>/run_manifest.json; a rerun resumes
where it stopped and refuses a changed configuration (evalgen/run.py).

A1 and A2 load Qwen on the GPU and run only with --gpu-ok, after a
CUDA / free-VRAM check. Check by hand that the C1 runs are not using
the GPU first. Prints counts only, never item text.
"""

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MIN_FREE_VRAM_GIB = 5.6

LIBRARIES = ("torch", "transformers", "sentence-transformers", "bitsandbytes", "accelerate")


def _commit():

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, encoding="utf-8", check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
            capture_output=True, encoding="utf-8", check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"

    return commit + ("-dirty" if dirty else "")


def _version(library):

    try:
        return importlib.metadata.version(library)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_identity():

    """
    Fields that define a run; a resumed run must match them exactly.
    """

    from evalgen.direct_prompt import DIRECT_PROMPT
    from evalgen.qwen_direct import MAX_NEW_TOKENS
    from evalgen.run import TOP_K
    from rag_verifier import config

    return {
        "code_commit": _commit(),
        "models": {
            "ranker": {"model": config.RANKER_MODEL, "revision": config.RANKER_REVISION},
            "qwen": {"model": config.QWEN_MODEL, "revision": config.QWEN_REVISION},
        },
        "direct_prompt_sha256": hashlib.sha256(DIRECT_PROMPT.encode("utf-8")).hexdigest(),
        "max_new_tokens": MAX_NEW_TOKENS,
        "top_k": TOP_K,
        "python": platform.python_version(),
        "libraries": {library: _version(library) for library in LIBRARIES},
    }


def default_backends():

    """
    The real backends; imported lazily so --help and CPU arms stay light.
    """

    def ranker():
        from rag_verifier import CrossEncoderRanker
        return CrossEncoderRanker(device="cpu")

    def relation():
        from rag_verifier import QwenRelationVerifier
        return QwenRelationVerifier()

    def direct():
        from evalgen.qwen_direct import QwenDirectGenerator
        return QwenDirectGenerator()

    return {"ranker": ranker, "relation": relation, "direct": direct}


def default_gpu_check():

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available: A1 and A2 need the GPU.")

    free, _ = torch.cuda.mem_get_info()
    free_gib = free / 1024 ** 3

    if free_gib < MIN_FREE_VRAM_GIB:
        raise SystemExit(f"Only {free_gib:.2f} GiB of free VRAM (need {MIN_FREE_VRAM_GIB}). Is something else running?")

    return torch.cuda.get_device_name(0)


def main(argv=None, backends=None, gpu_check=None):

    sys.path.insert(0, str(ROOT))

    from evalgen.run import ARMS, GPU_ARMS, run

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("items", help="items.jsonl produced by tools/generate_eval.py")
    parser.add_argument("--out", required=True, help="output folder (results/ is created inside)")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--gpu-ok", action="store_true",
                        help="allow A1 / A2 on the GPU (check by hand that the C1 runs are not using it)")
    args = parser.parse_args(argv)

    gpu_arms = [arm for arm in args.arms if arm in GPU_ARMS]

    if gpu_arms and not args.gpu_ok:
        parser.error(f"{', '.join(gpu_arms)} use the GPU: add --gpu-ok once the GPU is free")

    gpu_check = gpu_check or default_gpu_check
    session = {
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "arms": args.arms,
        "gpu": None,
    }

    def checked_gpu():
        session["gpu"] = gpu_check()

    written = run(
        args.items, args.out, args.arms,
        backends or default_backends(),
        run_identity(),
        gpu_check=checked_gpu if gpu_arms else None,
    )

    session["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    session["written"] = written

    with open(Path(args.out) / "run_sessions.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(session, sort_keys=True) + "\n")

    for arm, count in written.items():
        print(f"{arm}: {count} items written")

    return 0


if __name__ == "__main__":

    sys.exit(main())
