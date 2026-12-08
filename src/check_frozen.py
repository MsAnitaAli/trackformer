from argparse import Namespace
from collections import defaultdict
from pathlib import Path
import sys
import yaml

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trackformer.models import build_model
from trackformer.util.misc import nested_dict_to_namespace

DEFAULT_CFG = "models/jrdb_appearance2_seed1_testepoch/config.yaml"


def _normalize_namespaces(obj):
    if isinstance(obj, Namespace):
        return vars(obj)
    if isinstance(obj, dict):
        return {k: _normalize_namespaces(v) for k, v in obj.items()}
    return obj


def main(cfg_path: str = DEFAULT_CFG) -> None:
    cfg_file = Path(cfg_path)
    if not cfg_file.is_absolute() and not cfg_file.exists():
        alt = SRC_DIR.parent / cfg_file
        if alt.exists():
            cfg_file = alt

    with open(cfg_file, "r", encoding="utf-8") as f:
        raw_cfg = yaml.unsafe_load(f)

    args = nested_dict_to_namespace(_normalize_namespaces(raw_cfg))
    model, _, _ = build_model(args)

    by_prefix = defaultdict(int)
    exact_names = []
    trainable_total = 0
    frozen_total = 0

    for name, p in model.named_parameters():
        if p.requires_grad:
            trainable_total += p.numel()
        else:
            frozen_total += p.numel()
            prefix = ".".join(name.split(".")[:3])
            by_prefix[prefix] += p.numel()
            exact_names.append((name, p.numel(), tuple(p.shape)))

    print(f"Config used: {cfg_file}")
    print(f"Trainable params: {trainable_total:,}")
    print(f"Frozen params:    {frozen_total:,}\n")

    print("Frozen params by module prefix:")
    for prefix, count in sorted(by_prefix.items()):
        print(f"  {prefix}: {count:,}")

    print("\nFirst 25 frozen parameters (name, count, shape):")
    for name, count, shape in exact_names[:25]:
        print(f"  {name}: {count:,} {shape}")


if __name__ == "__main__":
    arg_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CFG
    main(arg_path)
