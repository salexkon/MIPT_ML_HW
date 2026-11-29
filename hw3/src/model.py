import torch.nn as nn


def _block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    """4 блока (две свёртки 3×3 + BatchNorm + ReLU + MaxPool) с 32, 64, 128, 256 каналами, затем глобальный пулинг и линейный слой."""

    def __init__(self, num_classes, dropout=0.3):
        super().__init__()
        self.backbone = nn.Sequential(_block(3, 32), _block(32, 64), _block(64, 128), _block(128, 256),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, num_classes))
        self.frozen = False

    def forward(self, x):
        return self.head(self.backbone(x))


def build_model(m_cfg, num_classes):
    """Строит модель по секции `model` конфигурации."""
    arch = m_cfg["arch"]
    if arch == "small_cnn":
        return SmallCNN(num_classes, m_cfg.get("dropout", 0.3))
