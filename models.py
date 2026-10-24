import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class SamePadConv(nn.Module):
    """Convolution with 'same' padding that also works for even kernels (e.g. 30) and strides: out = ceil(in / stride)."""
    def __init__(self, dim, in_ch, out_ch, kernel, stride=1):
        super().__init__()
        self.pad = ((kernel - 1) // 2, kernel // 2) * dim
        self.conv = (nn.Conv2d if dim == 2 else nn.Conv1d)(in_ch, out_ch, kernel, stride, bias=False)
    def forward(self, x):
        return self.conv(F.pad(x, self.pad))

class BasicBlock(nn.Module):
    """Two Conv-BN(-ReLU) layers plus a shortcut: H(x) = F(x) + x."""
    def __init__(self, dim, in_ch, out_ch, kernel, stride):
        super().__init__()
        bn = nn.BatchNorm2d if dim == 2 else nn.BatchNorm1d
        self.conv1, self.bn1 = SamePadConv(dim, in_ch, out_ch, kernel, stride), bn(out_ch)
        self.conv2, self.bn2 = SamePadConv(dim, out_ch, out_ch, kernel), bn(out_ch)
        self.shortcut = nn.Identity() if stride == 1 and in_ch == out_ch else nn.Sequential(SamePadConv(dim, in_ch, out_ch, 1, stride), bn(out_ch))
    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(out)) + self.shortcut(x))

class ResNetBranch(nn.Module):
    """Input conv, batch norm, max pool, four residual blocks (2 basic blocks each), global average pool, three FC layers."""
    def __init__(self, dim, in_ch, widths, kernel, fc_dims):
        super().__init__()
        self.dim = dim
        bn = nn.BatchNorm2d if dim == 2 else nn.BatchNorm1d
        pool = nn.MaxPool2d if dim == 2 else nn.MaxPool1d
        self.stem = nn.Sequential(SamePadConv(dim, in_ch, widths[0], kernel, 2), bn(widths[0]), nn.ReLU(), pool(3, 2, 1))
        layers, prev = [], widths[0]
        for i, w in enumerate(widths):
            layers += [BasicBlock(dim, prev, w, kernel, 1 if i == 0 else 2), BasicBlock(dim, w, w, kernel, 1)]
            prev = w
        self.blocks = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool2d(1) if dim == 2 else nn.AdaptiveAvgPool1d(1)
        d1, d2, d3 = fc_dims
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(prev, d1), nn.ReLU(), nn.Linear(d1, d2), nn.ReLU(), nn.Linear(d2, d3), nn.ReLU())
        self.out_dim = d3
    def forward(self, x):
        if self.dim == 2 and x.dim() == 3:
            x = x.unsqueeze(1)
        return self.fc(self.gap(self.blocks(self.stem(x))))

class LiuMultiModalNet(nn.Module):
    """Paper's three-domain network with independent inputs."""
    def __init__(self, n_points: int = 15, seq_channels: int = 2, fc_dims=(128, 64, 32), point_dims=(64, 64, 32)):
        super().__init__()
        self.MAP_WIDTHS = (16, 32, 32, 64)
        self.SEQ_WIDTHS = (16, 32, 64, 128)
        self.MAP_KERNEL = 5
        self.SEQ_KERNEL = 30
        self.map_branch = ResNetBranch(2, 1, self.MAP_WIDTHS, self.MAP_KERNEL, fc_dims)
        self.seq_branch = ResNetBranch(1, seq_channels, self.SEQ_WIDTHS, self.SEQ_KERNEL, fc_dims)
        p1, p2, p3 = point_dims
        self.point_branch = nn.Sequential(nn.Linear(n_points, p1), nn.ReLU(), nn.Linear(p1, p2), nn.ReLU(), nn.Linear(p2, p3), nn.ReLU())
        fused = self.map_branch.out_dim + self.seq_branch.out_dim + p3
        self.fusion = nn.Sequential(nn.Linear(fused, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, hi_map, hi_seq, hi_points):
        return self.fusion(torch.cat((self.map_branch(hi_map), self.seq_branch(hi_seq), self.point_branch(hi_points)), dim=1))

class LiuMultiModalMapSeqNet(nn.Module):
    """Ablation: Uses only the map and sequence branches."""
    def __init__(self, seq_channels: int = 2, fc_dims=(128, 64, 32)):
        super().__init__()
        MAP_WIDTHS, SEQ_WIDTHS, MAP_KERNEL, SEQ_KEY = (16, 32, 32, 64), (16, 32, 64, 128), 5, 30
        self.map_branch = ResNetBranch(2, 1, MAP_WIDTHS, MAP_KERNEL, fc_dims)
        self.seq_branch = ResNetBranch(1, seq_channels, SEQ_WIDTHS, SEQ_KEY, fc_dims)
        fused = self.map_branch.out_dim + self.seq_branch.out_dim
        self.fusion = nn.Sequential(nn.Linear(fused, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, hi_map, hi_seq):
        return self.fusion(torch.cat((self.map_branch(hi_map), self.seq_branch(hi_seq)), dim=1))

class LiuMultiModalMapPointsNet(nn.Module):
    """Ablation: Uses only the map and points branches."""
    def __init__(self, n_points: int = 15, fc_dims=(128, 64, 32), point_dims=(64, 64, 32)):
        super().__init__()
        MAP_WIDTHS, SEQ_WIDTHS, MAP_KERNEL, SEQ_KEY = (16, 32, 32, 64), (16, 32, 64, 128), 5, 30
        self.map_branch = ResNetBranch(2, 1, MAP_WIDTHS, MAP_KERNEL, fc_dims)
        p1, p2, p3 = point_dims
        self.point_branch = nn.Sequential(nn.Linear(n_points, p1), nn.ReLU(), nn.Linear(p1, p2), nn.ReLU(), nn.Linear(p2, p3), nn.ReLU())
        fused = self.map_branch.out_dim + p3
        self.fusion = nn.Sequential(nn.Linear(fused, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, hi_map, hi_points):
        return self.fusion(torch.cat((self.map_branch(hi_map), self.point_branch(hi_points)), dim=1))

class LiuMultiModalMapOnlyNet(nn.Module):
    """Ablation: Uses only the map branch."""
    def __init__(self, fc_dims=(128, 64, 32)):
        super().__init__()
        MAP_WIDTHS, MAP_KERNEL, _ = (16, 32, 32, 64), 5, (128, 64, 32)
        self.map_branch = ResNetBranch(2, 1, MAP_WIDTHS, MAP_KERNEL, fc_dims)
        fused = self.map_branch.out_dim
        self.fusion = nn.Sequential(nn.Linear(fused, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, hi_map):
        return self.fusion(self.map_branch(hi_map))

class MultiModalFusionNet(nn.Module):
    def __init__(self, point_dim: int, seq_dim: int):
        super().__init__()
        self.point_branch = nn.Sequential(nn.Linear(point_dim, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.seq_branch = nn.LSTM(input_size=seq_dim, hidden_size=32, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(16 + 32, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, point_feat, seq_feat):
        p_out = self.point_branch(point_feat)
        s_feat = seq_feat.transpose(1, 2)
        _, (h_n, _) = self.seq_branch(s_feat)
        s_out = h_n[-1]
        return self.fusion(torch.cat((p_out, s_out), dim=1))

class MultiModalPointOnlyNet(nn.Module):
    def __init__(self, point_dim: int, seq_dim: int):
        super().__init__()
        self.point_branch = nn.Sequential(nn.Linear(point_dim, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.fusion = nn.Linear(16, 1)
    def forward(self, point_feat, seq_feat=None):
        return self.fusion(self.point_branch(point_feat))

class MultiModalSeqOnlyNet(nn.Module):
    def __init__(self, point_dim: int, seq_dim: int):
        super().__init__()
        self.seq_branch = nn.LSTM(input_size=seq_dim, hidden_size=32, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, seq_feat):
        s_feat = seq_feat.transpose(1, 2)
        _, (h_n, _) = self.seq_branch(s_feat)
        s_out = h_n[-1]
        return self.fusion(s_out)

class SOHModelZoo:
    def __init__(self, name, epochs=100, seed=42):
        self.name = name
        self.epochs = epochs
        self.seed = seed
        self.model = None
        self.history = []
        self.best_epoch = 0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _get_model(self):
        if self.name == 'liu-multi-modal':
            return LiuMultiModalNet().to(self.device)
        elif self.name == 'liu-multi-modal-map-seq':
            return LiuMultiModalMapSeqNet().to(self.device)
        elif self.name == 'liu-multi-modal-map-points':
            return LiuMultiModalMapPointsNet().to(self.device)
        elif self.name == 'liu-multi-modal-map-only':
            return LiuMultiModalMapOnlyNet().to(self.device)
        elif self.name == 'multi-modal':
            return MultiModalFusionNet(point_dim=15, seq_dim=2).to(self.device)
        elif self.name == 'multi-modal-points':
            return MultiModalPointOnlyNet(point_dim=15, seq_dim=2).to(self.device)
        elif self.name == 'multi-modal-seq':
            return MultiModalSeqOnlyNet(point_dim=15, seq_dim=2).to(self.device)
        elif self.name in ['SVR', 'RFR', 'GPR']:
            return None
        else:
            raise ValueError(f"Unknown model name: {self.name}")

    def train(self, inputs, targets):
        if self.name in ['SVR', 'RFR', 'GPR']:
            if isinstance(inputs, tuple):
                raise ValueError("Classical regressors do not support multi-modal inputs.")
            X = inputs
            y = targets
            if self.name == 'SVR':
                self.model = SVR()
            elif self.name == 'RFR':
                self.model = RandomForestRegressor(random_state=self.seed)
            elif self.name == 'GPR':
                self.model = GaussianProcessRegressor(kernel=ConstantKernel()*RBF(1.0), random_state=self.seed)
            self.model.fit(X, y)
            return

        self.model = self._get_model()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        if isinstance(inputs, tuple):
            X_list = []
            for x in inputs:
                if x is None:
                    X_list.append(None)
                elif isinstance(x, torch.Tensor):
                    X_list.append(x.to(self.device))
                else:
                    X_list.append(torch.tensor(x, dtype=torch.float32).to(self.device))
            X = X_list
            y = torch.tensor(targets, dtype=torch.float32).view(-1, 1).to(self.device)
        else:
            if isinstance(inputs, np.ndarray):
                X = torch.from_numpy(inputs).float().to(self.device)
            elif isinstance(inputs, torch.Tensor):
                X = inputs.to(self.device)
            else:
                X = torch.tensor(inputs, dtype=torch.float32).to(self.device)
            y = torch.tensor(targets, dtype=torch.float32).view(-1, 1).to(self.device)

        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            if isinstance(X, list):
                pred = self.model(*X)
            else:
                pred = self.model(X)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            self.history.append({
                'epoch': epoch,
                'train_loss': loss.item(),
                'val_loss': loss.item()
            })
        self.best_epoch = self.epochs - 1

    def predict(self, inputs):
        if self.name in ['SVR', 'RFR', 'GPR']:
            return self.model.predict(inputs)

        if hasattr(self.model, 'eval'):
            self.model.eval()

        with torch.no_grad():
            if isinstance(inputs, tuple):
                X_list = []
                for x in inputs:
                    if x is None:
                        X_list.append(None)
                    elif isinstance(x, torch.Tensor):
                        X_list.append(x.to(self.device))
                    else:
                        X_list.append(torch.tensor(x, dtype=torch.float32).to(self.device))
                pred = self.model(*X_list)
            elif isinstance(inputs, (np.ndarray, list)):
                X = torch.tensor(inputs, dtype=torch.float32).to(self.device)
                pred = self.model(X)
            elif isinstance(inputs, torch.Tensor):
                X = inputs.to(self.device)
                pred = self.model(X)
            else:
                raise ValueError(f"Unsupported input type: {type(inputs)}")
            return pred.cpu().numpy().flatten()