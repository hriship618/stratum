import torch
import numpy as np


class DiskSource:
    def __init__(self, path):
        self.array = np.load(path, mmap_mode="r")
        self.shape = self.array.shape
        self.bytes_per_element = self.array.dtype.itemsize

    def read_region(self, region):
        y0, y1, x0, x1 = region
        tile = self.array[:, :, y0:y1, x0:x1]

        return torch.from_numpy(tile.copy())

class TensorSource:
    def __init__(self, tensor):
        self.tensor = tensor
        self.shape = tensor.shape
        self.bytes_per_element = tensor.element_size()

    def read_region(self, region):
        y0, y1, x0, x1 = region
        return self.tensor[:, :, y0:y1, x0:x1]

class TensorSink:
    def __init__(self, shape, dtype):
        self.tensor = torch.empty(shape, dtype=dtype, device="cpu")

    def write_region(self, region, tile):
        y0, y1, x0, x1 = region
        self.tensor[:, :, y0:y1, x0:x1] = tile.cpu()

    def finish(self):
        return self.tensor

class DiskSink:
    def __init__(self, path, shape, dtype):
        self.path = path
        np_dtype = torch.empty((), dtype=dtype).numpy().dtype

        self.array = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=np_dtype,
            shape=tuple(shape),
        )

    def write_region(self, region, tile):
        y0, y1, x0, x1 = region
        self.array[:, :, y0:y1, x0:x1] = tile.detach().cpu().numpy()

    def finish(self):
        self.array.flush()
        return self.path

def as_source(x):
    if isinstance(x, torch.Tensor):
        return TensorSource(x)

    return x
