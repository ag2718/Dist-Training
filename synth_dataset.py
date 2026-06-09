import torch
from torch.utils.data import TensorDataset

from teacher_model import MLP


def generate_dataset(num_samples, input_dim, hidden_dim, output_dim, num_layers):
    teacher = MLP(input_dim, hidden_dim, output_dim, num_layers)
    teacher.eval()

    X = torch.randn(num_samples, input_dim)
    with torch.no_grad():
        y = teacher(X)

    return TensorDataset(X, y)
