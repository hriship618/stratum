import torch
import torch.nn.functional as F
import stratum_native
import numpy as np
import tempfile
from pathlib import Path
if __package__:
    from .memory_planner import choose_tile_size, estimate_network_bytes
    from .model_analysis import extract_conv_specs, find_global_layers
    from .tensor_io import (
        DiskSink,
        DiskSource,
        TensorSink,
        TensorSource,
        as_source,
    )
else:
    from memory_planner import choose_tile_size, estimate_network_bytes
    from model_analysis import extract_conv_specs, find_global_layers
    from tensor_io import (
        DiskSink,
        DiskSource,
        TensorSink,
        TensorSource,
        as_source,
    )

@torch.inference_mode()
def test_disk_source():
    torch.manual_seed(42)

    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, padding=1),
        torch.nn.InstanceNorm2d(8),
        torch.nn.ReLU(),
        torch.nn.Conv2d(8, 1, 3, padding=1),
    )
    model.eval()

    x = torch.randn(1, 1, 151, 207)
    reference = model(x)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input.npy"
        np.save(path, x.numpy())

        source = DiskSource(path)
        actual = tiled_inference(model, source, 64, 64)
        del source

    print("Disk source error:", (actual - reference).abs().max().item())

    torch.testing.assert_close(
        actual, reference, atol=1e-5, rtol=1e-5
    )

class StreamingStats:
    def __init__(self):
        self.sum = None
        self.sq_sum = None
        self.count = 0

    def update(self, tile):
        tile = tile.to(torch.float64)
        if self.sum is None:
            self.sum = tile.sum(dim=(-2, -1))
            self.sq_sum = (tile ** 2).sum(dim=(-2, -1))
        else:
            self.sum += tile.sum(dim=(-2, -1))
            self.sq_sum += (tile ** 2).sum(dim=(-2, -1))
        self.count += tile.shape[-2] * tile.shape[-1]


    def finalize(self):
        mean = self.sum / self.count
        var = torch.clamp(self.sq_sum / self.count - mean ** 2, min=0.0)
        return mean, var

def test_streaming_stats():
    torch.manual_seed(42)
    x = torch.randn(2, 8, 151, 207)

    stats = StreamingStats()

    for y in range(0, 151, 64):
        for z in range(0, 207, 64):
            stats.update(x[:, :, y:y+64, z:z+64])

    mean, var = stats.finalize()

    reference = x.double()
    ref_mean = reference.mean(dim=(-2, -1))
    ref_var = reference.var(dim=(-2, -1), correction=0)

    print("Mean error:", (mean - ref_mean).abs().max().item())
    print("Variance error:", (var - ref_var).abs().max().item())

    torch.testing.assert_close(mean, ref_mean)
    torch.testing.assert_close(var, ref_var)

def execute_conv_tile(conv, input_tile, padding):
    input_padded = F.pad(input_tile, padding)
    output = F.conv2d(
        input_padded,
        conv.weight,
        conv.bias,
        conv.stride,
        padding=0,
        dilation=conv.dilation,
        groups=conv.groups,
    )
    return output


def execute_tile(layers, x, tile_plan, norm_stats=None, device=None):
    output_region, layer_plans = tile_plan

    input_region = layer_plans[0][0] if layer_plans else output_region
    if device is None:
        device = model_device(layers)
    source = as_source(x)
    current = source.read_region(input_region).to(device)

    conv_idx = 0
    for idx, layer in enumerate(layers):
        if isinstance(layer, torch.nn.Conv2d):
            _, _, padding = layer_plans[conv_idx]
            current = execute_conv_tile(layer, current, padding)
            conv_idx += 1
        elif isinstance(layer, torch.nn.ReLU):
            current = F.relu(current, inplace=False)
        elif isinstance(layer, torch.nn.InstanceNorm2d):
            if layer.training:
                raise ValueError("Model must be in evaluation mode")
            if layer.track_running_stats:
                current = layer(current)
            else:
                if norm_stats is None or idx not in norm_stats:
                    raise ValueError(f"Missing global statistics for layer {idx}")
                mean, var = norm_stats[idx]
                current = execute_instance_norm(layer, current, mean, var)
        else:
            raise NotImplementedError(
                f"Unsupported layer type: {type(layer).__name__}"
            )

    return current

def execute_network(layers, x, plans, norm_stats=None, output_path=None):
    out_height = max(plan[0][1] for plan in plans)
    out_width = max(plan[0][3] for plan in plans)

    sink = None
    for tile_plan in plans:
        tile = execute_tile(layers, x, tile_plan, norm_stats)
        if sink is None:
            shape = (
                tile.shape[0],
                tile.shape[1],
                out_height,
                out_width,
            )
            if output_path is None:
                sink = TensorSink(shape, tile.dtype)
            else:
                sink = DiskSink(output_path, shape, tile.dtype)
        sink.write_region(tile_plan[0], tile)
        del tile

    return sink.finish()


@torch.inference_mode()
def tiled_inference(
    model,
    x,
    tile_height=None,
    tile_width=None,
    output_path=None,
    *,
    memory_budget_mb=None,
):
    x = as_source(x)
    if memory_budget_mb is not None:
        if tile_height is not None or tile_width is not None:
            raise ValueError("Specify either tile dimensions or a memory budget")
        if isinstance(x, TensorSource) and x.tensor.device.type != "cpu":
            raise ValueError("Memory-budgeted input must reside in RAM or on disk")
        tile_height, tile_width = choose_tile_size(
            model,
            x.shape,
            x.bytes_per_element,
            int(memory_budget_mb * 1024**2),
        )
    elif tile_height is None or tile_width is None:
        raise ValueError("Tile dimensions or memory budget required")

    norm_stats = {}
    for idx in find_global_layers(model):
        norm_stats[idx] = collect_norm_stats(
            model, x, idx, tile_height, tile_width, norm_stats
        )

    specs = extract_conv_specs(model)
    height, width = x.shape[-2:]
    plans = stratum_native.plan_network(
        specs, height, width, tile_height, tile_width
    )
    return execute_network(model, x, plans, norm_stats, output_path)


@torch.inference_mode()
def collect_norm_stats(
    layers, x, norm_idx, tile_height, tile_width, norm_stats=None
):
    prefix = layers[:norm_idx]
    specs = extract_conv_specs(prefix)
    height, width = x.shape[-2:]
    plans = stratum_native.plan_network(
        specs, height, width, tile_height, tile_width
    )

    stats = StreamingStats()
    device = model_device(layers)
    for plan in plans:
        stats.update(execute_tile(prefix, x, plan, norm_stats, device))

    return stats.finalize()

def execute_instance_norm(layer, tile, mean, var):
    epsilon = layer.eps
    mean = mean[:, :, None, None]
    var = var[:, :, None, None]

    res = (tile - mean) / torch.sqrt(var + epsilon)

    if layer.affine:
        res = (
            res * layer.weight[None, :, None, None]
            + layer.bias[None, :, None, None]
        )

    return res.to(tile.dtype)

@torch.inference_mode()
def test_instance_norm():
    torch.manual_seed(42)

    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.InstanceNorm2d(8, affine=True),
    )
    model.eval()

    x = torch.randn(2, 1, 151, 207)

    mean, var = collect_norm_stats(model, x, 2, 64, 64)

    features = model[:2](x)
    tile = features[:, :, 20:84, 30:94]

    actual = execute_instance_norm(model[2], tile, mean, var)
    expected = model[2](features)[:, :, 20:84, 30:94]

    print("Norm error:", (actual - expected).abs().max().item())

    torch.testing.assert_close(
        actual, expected, atol=1e-6, rtol=1e-5
    )

@torch.inference_mode()
def test_multi_norm():
    torch.manual_seed(42)

    model = torch.nn.Sequential(
        torch.nn.Conv2d(
            2, 8,
            kernel_size=(3, 5),
            stride=(2, 3),
            padding=(1, 2),
        ),
        torch.nn.ReLU(),
        torch.nn.InstanceNorm2d(8, affine=True),
        torch.nn.Conv2d(
            8, 8,
            kernel_size=3,
            dilation=(2, 1),
            padding=(2, 1),
        ),
        torch.nn.ReLU(),
        torch.nn.InstanceNorm2d(8),
        torch.nn.Conv2d(8, 3, 3, padding=0),
    )
    model.eval()

    # Test nontrivial learned normalization parameters
    model[2].weight.uniform_(0.5, 1.5)
    model[2].bias.uniform_(-0.2, 0.2)

    x = torch.randn(2, 2, 151, 207)
    reference = model(x)

    print("Global layers:", find_global_layers(model))

    for th, tw in [(23, 17), (64, 64), (100, 100)]:
        tiled = tiled_inference(model, x, th, tw)
        error = (tiled - reference).abs()

        print("Tile size:", (th, tw))
        print("Output shape:", tiled.shape)
        print("Mean error:", error.mean().item())
        print("Max error:", error.max().item())

        torch.testing.assert_close(
            tiled, reference, atol=1e-5, rtol=1e-5
        )

@torch.inference_mode()
def test_disk_to_disk():
    torch.manual_seed(42)

    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, stride=2, padding=1),
        torch.nn.InstanceNorm2d(8),
        torch.nn.ReLU(),
        torch.nn.Conv2d(8, 8, 3, padding=1),
        torch.nn.InstanceNorm2d(8),
        torch.nn.Conv2d(8, 2, 3, padding=1),
    )
    model.eval()

    x = torch.randn(1, 1, 151, 207)
    reference = model(x)

    with tempfile.TemporaryDirectory() as directory:
        input_path = Path(directory) / "input.npy"
        output_path = Path(directory) / "output.npy"

        np.save(input_path, x.numpy())

        source = DiskSource(input_path)

        result_path = tiled_inference(
            model, source, 32, 32,
            output_path=output_path
        )

        del source
        actual = torch.from_numpy(np.load(result_path))

    print("Disk-to-disk output shape:", actual.shape)
    print("Disk-to-disk error:", (actual - reference).abs().max().item())

    torch.testing.assert_close(
        actual, reference, atol=1e-5, rtol=1e-5
    )


@torch.inference_mode()
def test_memory_budget():
    torch.manual_seed(42)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, padding=1),
        torch.nn.InstanceNorm2d(8),
        torch.nn.ReLU(),
        torch.nn.Conv2d(8, 8, 3, padding=1),
        torch.nn.InstanceNorm2d(8),
        torch.nn.Conv2d(8, 2, 3, padding=1),
    )
    model.eval()
    x = torch.randn(1, 1, 256, 384)
    reference = model(x)

    for budget in [1, 4]:
        budget_bytes = budget * 1024**2
        th, tw = choose_tile_size(
            model, x.shape, x.element_size(), budget_bytes
        )
        estimated = estimate_network_bytes(
            model, x.shape, th, tw, x.element_size()
        )
        tiled = tiled_inference(
            model, x, memory_budget_mb=budget
        )
        print("Budget:", budget, "MiB")
        print("Selected tile:", (th, tw))
        print("Estimated memory:", estimated / 1024**2, "MiB")
        print("Max error:", (tiled - reference).abs().max().item())

        assert estimated <= budget_bytes * 0.8
        torch.testing.assert_close(
            tiled, reference, atol=1e-5, rtol=1e-5
        )


def model_device(model):
    for param in model.parameters():
        return param.device

    for buffer in model.buffers():
        return buffer.device

    return torch.device("cpu")

def main():
    test_streaming_stats()
    test_instance_norm()
    test_multi_norm()
    test_disk_source()
    test_disk_to_disk()
    test_memory_budget()
    torch.manual_seed(42)

    model = torch.nn.Sequential(
        torch.nn.Conv2d(
            2, 8,
            kernel_size=(3, 5),
            stride=(2, 3),
            padding=(1, 2),
        ),
        torch.nn.ReLU(),
        torch.nn.Conv2d(
            8, 8,
            kernel_size=3,
            dilation=(2, 1),
            padding=(2, 1),
        ),
        torch.nn.ReLU(),
        torch.nn.Conv2d(8, 3, kernel_size=3, padding=0),
    )
    model.eval()

    x = torch.randn(2, 2, 151, 207)

    with torch.inference_mode():
        reference = model(x)

        for th, tw in [(23, 17), (64, 64), (100, 100)]:
            tiled = tiled_inference(model, x, th, tw)

            print("Tile size:", (th, tw))
            print("Output shape:", tiled.shape)
            print("Max error:", (tiled - reference).abs().max().item())

            torch.testing.assert_close(
                tiled, reference, atol=1e-6, rtol=1e-5
            )

if __name__ == "__main__":
    main()