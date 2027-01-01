import torch
import torch.nn.functional as F
import stratum_native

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


def execute_tile(layers, x, tile_plan):
    output_region, layer_plans = tile_plan

    input_region, _, _ = layer_plans[0]
    y0, y1, x0, x1 = input_region
    current = x[:, :, y0:y1, x0:x1]

    conv_idx = 0
    for layer in layers:
        if isinstance(layer, torch.nn.Conv2d):
            _, _, padding = layer_plans[conv_idx]
            current = execute_conv_tile(layer, current, padding)
            conv_idx += 1
        elif isinstance(layer, torch.nn.ReLU):
            current = layer(current)
        else:
            raise NotImplementedError(
                f"Unsupported layer type: {type(layer).__name__}"
            )

    return current

def execute_network(layers, x, plans):
    out_height = max(plan[0][1] for plan in plans)
    out_width = max(plan[0][3] for plan in plans)

    first_plan = plans[0]
    tile = execute_tile(layers, x, first_plan)
    output = tile.new_empty(
        (tile.shape[0], tile.shape[1], out_height, out_width)
    )

    y0, y1, x0, x1 = first_plan[0]
    output[:, :, y0:y1, x0:x1] = tile

    for tile_plan in plans[1:]:
        tile = execute_tile(layers, x, tile_plan)
        y0, y1, x0, x1 = tile_plan[0]
        output[:, :, y0:y1, x0:x1] = tile

    return output


def extract_conv_specs(layers):
    specs = []

    for layer in layers:
        if isinstance(layer, torch.nn.Conv2d):
            if layer.padding_mode != "zeros" or isinstance(layer.padding, str):
                raise NotImplementedError("Unsupported padding")

            k = layer.kernel_size
            s = layer.stride
            p = layer.padding
            d = layer.dilation

            y = (k[0], s[0], p[0], d[0])
            x = (k[1], s[1], p[1], d[1])

            specs.append((y, x))

        elif isinstance(layer, torch.nn.ReLU):
            continue

        else:
            raise NotImplementedError(
                f"Unsupported layer: {type(layer).__name__}"
            )

    return specs


@torch.inference_mode()
def tiled_inference(model, x, tile_height, tile_width):
    specs = extract_conv_specs(model)
    height, width = x.shape[-2:]
    plans = stratum_native.plan_network(
        specs, height, width, tile_height, tile_width
    )
    return execute_network(model, x, plans)

def find_global_layers(layers):
    global_layers = []
    for idx, layer in enumerate(layers):
        if isinstance(layer, torch.nn.InstanceNorm2d):
            if not layer.track_running_stats:
                global_layers.append(idx)
    return global_layers

def main():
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