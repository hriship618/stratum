import torch 

class SimpleCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(8, 1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x):
        return self.net(x)

#split 512x512 into 64 64x64 tiles and run cnn on each part
def naive_tiling_inf(model, x, tile_size):
    


def main():
    torch.manual_seed(42) 
    model = SimpleCNN(); 
    model.eval()

    input_tensor = torch.randn(1, 1, 512, 512)  
    with torch.inference_mode():
        output_tensor = model(input_tensor)

    print(output_tensor.shape)

if __name__ == "__main__":
    main()