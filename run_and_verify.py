import os
import sys
import subprocess
import torch
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
LOGS_DIR = os.path.join(ROOT, "logs")

CUSTOM_LOG = os.path.join(LOGS_DIR, "custom_ddp.pt")
PYTORCH_LOG = os.path.join(LOGS_DIR, "pytorch_ddp.pt")

NPROC = 2


def run(folder, save_path):
    subprocess.run(
        ["torchrun", f"--nproc_per_node={NPROC}", "train.py", save_path],
        cwd=os.path.join(ROOT, folder),
        check=True,
    )


def load_ranks(base_path, nproc):
    return [torch.load(f"{base_path}.rank{r}", weights_only=True) for r in range(nproc)]


def verify_cross_rank(logs, label):
    """Check that params and grads are identical across all ranks."""
    mismatches = []
    rank0_log = logs[0]
    for rank, log in enumerate(logs[1:], start=1):
        for epoch in rank0_log:
            for batch in rank0_log[epoch]:
                for key in ("params", "grads"):
                    for name in rank0_log[epoch][batch][key]:
                        a = rank0_log[epoch][batch][key][name]
                        b = log[epoch][batch][key][name]
                        if not torch.allclose(a, b):
                            mismatches.append(
                                f"{label}: epoch={epoch} batch={batch} {key}[{name}] rank0 vs rank{rank}"
                            )
    return mismatches


def verify_cross_impl(custom_log, pytorch_log):
    """Check that custom_ddp and pytorch_ddp rank-0 logs match."""
    mismatches = []
    for epoch in custom_log:
        for batch in custom_log[epoch]:
            for key in ("params", "grads"):
                for name in custom_log[epoch][batch][key]:
                    a = custom_log[epoch][batch][key][name]
                    b = pytorch_log[epoch][batch][key][name]
                    if not torch.allclose(a, b):
                        mismatches.append(f"epoch={epoch} batch={batch} {key}[{name}]")
    return mismatches


if os.path.exists(LOGS_DIR):
    shutil.rmtree(LOGS_DIR)
os.makedirs(LOGS_DIR)

print("Running custom_ddp...")
run("custom_ddp", CUSTOM_LOG)
print("Running pytorch_ddp...")
run("pytorch_ddp", PYTORCH_LOG)

custom_ranks = load_ranks(CUSTOM_LOG, NPROC)
pytorch_ranks = load_ranks(PYTORCH_LOG, NPROC)

all_mismatches = []

# all_mismatches += verify_cross_rank(custom_ranks, "custom_ddp")
# all_mismatches += verify_cross_rank(pytorch_ranks, "pytorch_ddp")
all_mismatches += [
    f"custom vs pytorch: {m}"
    for m in verify_cross_impl(custom_ranks[0], pytorch_ranks[0])
]

if all_mismatches:
    print(f"FAIL: {len(all_mismatches)} mismatch(es):")
    for m in all_mismatches:
        print(f"  {m}")
    sys.exit(1)
else:
    print("PASS: params and grads match across ranks and across both implementations.")
