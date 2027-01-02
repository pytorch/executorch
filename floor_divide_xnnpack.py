import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower


class IntFloorDivScalar(torch.nn.Module):
    def __init__(self, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        return x // self.divisor


inputs = (torch.randint(-10, 10, (3, 4), dtype=torch.int32),)
module = IntFloorDivScalar(3).eval()
ep = torch.export.export(module, inputs)
for node in ep.graph_module.graph.nodes:
    if node.target == torch.ops.aten.floor_divide.default:
        print("Floor Divide Target and Schema:")
        print(node.target)
        print(node.target._schema)
ep.graph_module.graph.print_tabular()
edge = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
