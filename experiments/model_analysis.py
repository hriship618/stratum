import torch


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
        elif isinstance(layer, (torch.nn.ReLU, torch.nn.InstanceNorm2d)):
            continue
        else:
            raise NotImplementedError(
                f"Unsupported layer: {type(layer).__name__}"
            )

    return specs


def find_global_layers(layers):
    global_layers = []
    for idx, layer in enumerate(layers):
        if isinstance(layer, torch.nn.InstanceNorm2d):
            if not layer.track_running_stats:
                global_layers.append(idx)
    return global_layers
