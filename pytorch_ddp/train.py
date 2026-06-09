import os
import sys
import json
import contextlib
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from teacher_model import MLP
from synth_dataset import generate_dataset

with open(os.path.join(ROOT, "config.json")) as f:
    CONFIG = json.load(f)


def main():
    save_path = sys.argv[1]
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    dist.init_process_group(backend="gloo")
    torch.manual_seed(0)

    model = MLP(
        CONFIG["input_dim"],
        CONFIG["hidden_dim"],
        CONFIG["output_dim"],
        CONFIG["num_layers"],
    )
    model = DDP(model)

    dataset = generate_dataset(
        CONFIG["num_samples"],
        CONFIG["input_dim"],
        CONFIG["hidden_dim"],
        CONFIG["output_dim"],
        CONFIG["num_layers"],
    )
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=False
    )
    loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], sampler=sampler)

    optimizer = torch.optim.SGD(model.parameters(), lr=CONFIG["lr"])
    loss_fn = torch.nn.MSELoss()

    log = {}
    for epoch in range(CONFIG["epochs"]):
        sampler.set_epoch(epoch)
        log[epoch] = {}
        for batch_idx, (X, y) in enumerate(loader):
            if batch_idx % CONFIG["grad_accum_steps"] == 0:
                optimizer.zero_grad()

            last_batch = (
                batch_idx % CONFIG["grad_accum_steps"] == CONFIG["grad_accum_steps"] - 1
            )

            with model.no_sync() if not last_batch else contextlib.nullcontext():
                pred = model(X)
                loss = loss_fn(pred, y)
                loss.backward()

            log[epoch][batch_idx] = {
                "params": {
                    k: v.detach().clone() for k, v in model.module.named_parameters()
                },
                "grads": {
                    k: p.grad.detach().clone()
                    for k, p in model.module.named_parameters()
                },
            }

            if last_batch:
                optimizer.step()

    torch.save(log, f"{save_path}.rank{rank}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
