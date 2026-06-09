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

    REDUCE_CURRENT_BATCH = False

    # Register gradient hooks to do all-reduce after backward on gradient
    def make_all_reduce_param_grad(p):

        def all_reduce_param_grad(grad):
            if REDUCE_CURRENT_BATCH:
                curr = p.grad if p.grad is not None else torch.zeros_like(grad)
                total = curr + grad
                dist.all_reduce(total, op=dist.ReduceOp.AVG)
                return total - curr
            return grad

        return all_reduce_param_grad

    for p in model.parameters():
        p.register_hook(make_all_reduce_param_grad(p))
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
            if batch_idx % CONFIG["grad_accum_steps"] == 0:
                optimizer.zero_grad()

            last_batch = (
                batch_idx % CONFIG["grad_accum_steps"] == CONFIG["grad_accum_steps"] - 1
            )

            pred = model(X)
            loss = loss_fn(pred, y)

            REDUCE_CURRENT_BATCH = last_batch
            loss.backward()

            log[epoch][batch_idx] = {
                "params": {k: v.detach().clone() for k, v in model.named_parameters()},
                "grads": {
                    k: p.grad.detach().clone() for k, p in model.named_parameters()
                },
            }

            if last_batch:
                optimizer.step()

    torch.save(log, f"{save_path}.rank{rank}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
