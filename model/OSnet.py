import torch.nn as nn

class LightConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ELU(),

            nn.Conv2d(out_channels, out_channels, groups=out_channels, padding=1, kernel_size=3, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ELU(),
        )

    def forward(self, x):
        return self.layers(x)


class ChannelGate(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ELU(),

            nn.Conv2d(out_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.layers(x)

class OSBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid_channels = out_channels // 4

        self.activation_func = nn.ELU()
        self.first_layer = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ELU()
        )
        if in_channels != out_channels:
            self.x_intermediate_layer = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.x_intermediate_layer = nn.Identity()

        self.parallel_one = nn.Sequential(
            LightConv(mid_channels, mid_channels),
        )
        self.parallel_two = nn.Sequential(
            *[LightConv(mid_channels, mid_channels) for i in range(2)],
        )
        self.parallel_three = nn.Sequential(
            *[LightConv(mid_channels, mid_channels) for i in range(3)],
        )
        self.parallel_four = nn.Sequential(
            *[LightConv(mid_channels, mid_channels) for i in range(4)],
        )

        self.gate = ChannelGate(mid_channels, mid_channels // 16)

        self.intermediate_layer = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        first = self.first_layer(x)
        residual = self.x_intermediate_layer(x)

        one = self.gate(self.parallel_one(first))
        two = self.gate(self.parallel_two(first))
        three = self.gate(self.parallel_three(first))
        four = self.gate(self.parallel_four(first))

        mid_result = one + two + three + four
        pre_result = self.intermediate_layer(mid_result)
        result = pre_result + residual

        return self.activation_func(result)


class TransitionLayer(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ELU(),

            nn.AvgPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        return self.layers(x)


class OSnet(nn.Module):
    def __init__(self):
        super().__init__()

        # Bx3x256x128


        self.osnet = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            OSBlock(in_channels=64, out_channels=256),
            OSBlock(in_channels=256, out_channels=256),
            TransitionLayer(in_channels=256),

            OSBlock(in_channels=256, out_channels=384),
            OSBlock(in_channels=384, out_channels=384),
            TransitionLayer(in_channels=384),

            OSBlock(in_channels=384, out_channels=512),
            OSBlock(in_channels=512, out_channels=512),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=1),

            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ELU()
        )

    def forward(self, x):
        return self.osnet(x)
