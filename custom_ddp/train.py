import os
import sys
import json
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

    # Register gradient hooks to do all-reduce after backward on gradient
    def all_reduce_param_grad(grad):
        dist.all_reduce(grad, op=dist.ReduceOp.AVG)
        return grad

    for p in model.parameters():
        p.register_hook(all_reduce_param_grad)
    ###################

    dataset = generate_dataset(
        CONFIG["num_samples"],
        CONFIG["input_dim"],
        CONFIG["hidden_dim"],
        CONFIG["output_dim"],
        CONFIG["num_layers"],
    )

    sampler = list(range(rank, len(dataset), world_size))
    loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], sampler=sampler)

    optimizer = torch.optim.SGD(model.parameters(), lr=CONFIG["lr"])
    loss_fn = torch.nn.MSELoss()

    log = {}
    for epoch in range(CONFIG["epochs"]):
        log[epoch] = {}
        for batch_idx, (X, y) in enumerate(loader):
            optimizer.zero_grad()
            pred = model(X)
            loss = loss_fn(pred, y)
            loss.backward()

            log[epoch][batch_idx] = {
                "params": {k: v.detach().clone() for k, v in model.named_parameters()},
                "grads": {
                    k: p.grad.detach().clone() for k, p in model.named_parameters()
                },
            }

            optimizer.step()

    torch.save(log, f"{save_path}.rank{rank}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
