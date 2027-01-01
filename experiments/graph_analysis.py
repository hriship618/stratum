from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.fx import symbolic_trace


@dataclass
class GraphNode:
    name: str
    kind: str
    inputs: list[str]
    module: nn.Module | None = None


@dataclass
class ModelGraph:
    nodes: list[GraphNode]
    output: str


def trace_model(model) -> ModelGraph:
    traced = symbolic_trace(model)
    nodes = []

    for node in traced.graph.nodes:
        