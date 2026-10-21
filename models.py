import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
import numpy as np
import pandas as pd

class MultiModalFusionNet(nn.Module):
    def __init__(self, point_dim: int, seq_dim: int):
        super(MultiModalFusionNet, self).__init__()
        self.point_branch = nn.Sequential(nn.Linear(point_dim, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.seq_branch = nn.LSTM(input_size=seq_dim, hidden_size=32, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(16 + 32, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, point_feat, seq_feat):
        p_out = self.point_branch(point_feat)
        _, (h_n, _) = self.seq_branch(seq_feat)
        s_out = h_n[-1]
        return self.fusion(torch.cat((p_out, s_out), dim=1))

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
        return self.fc(self.gap(self.blocks(self.stem(x))))

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class LiuMultiModalNet(nn.Module):
    """Paper's three-domain network with independent inputs.

    hi_map:    (batch, 1, 96, 96)  2D cell-voltage HI map          -> 2D ResNet
    hi_seq:    (batch, 2, L)       charge-capacity and temperature -> 1D ResNet
    hi_points: (batch, 15)         scalar HI points                -> fully connected layers
    """
    # Filters, basic-block count and kernels follow Supplementary Note 4, model M0 (2.9M parameters).
    # The FC widths are not published; they are an approximation.
    MAP_WIDTHS, SEQ_WIDTHS, MAP_KERNEL, SEQ_KERNEL = (16, 32, 32, 64), (16, 32, 64, 128), 5, 30

    def __init__(self, n_points: int = 15, seq_channels: int = 2, fc_dims=(128, 64, 32), point_dims=(64, 64, 32)):
        super().__init__()
        self.map_branch = ResNetBranch(2, 1, self.MAP_WIDTHS, self.MAP_KERNEL, fc_dims)
        self.seq_branch = ResNetBranch(1, seq_channels, self.SEQ_WIDTHS, self.SEQ_KERNEL, fc_dims)
        p1, p2, p3 = point_dims
        self.point_branch = nn.Sequential(nn.Linear(n_points, p1), nn.ReLU(), nn.Linear(p1, p2), nn.ReLU(), nn.Linear(p2, p3), nn.ReLU())
        fused = self.map_branch.out_dim + self.seq_branch.out_dim + p3
        self.fusion = nn.Sequential(nn.Linear(fused, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, hi_map, hi_seq, hi_points):
        return self.fusion(torch.cat((self.map_branch(hi_map), self.seq_branch(hi_seq), self.point_branch(hi_points)), dim=1))

class LiuTrainer:
    """Trains and applies LiuMultiModalNet. All training settings live here, not in SOHModelZoo."""
    def __init__(self, epochs=100, batch_size=64, lr=1e-3, warmup_epochs=10, decay=0.95, seed=None, verbose=True):
        self.model = None
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.warmup_epochs, self.decay = warmup_epochs, decay
        self.seed, self.verbose = seed, verbose
    def _fit_scalers(self, hi_map, hi_seq, hi_points):
        # statistics come from the training samples only
        self.map_mu, self.map_sd = hi_map.mean(), hi_map.std() + 1e-8
        self.seq_mu = hi_seq.mean(axis=(0, 2), keepdims=True)
        self.seq_sd = hi_seq.std(axis=(0, 2), keepdims=True) + 1e-8
        self.pt_mu, self.pt_sd = hi_points.mean(0), hi_points.std(0) + 1e-8
    def _to_tensors(self, X):
        hi_map, hi_seq, hi_points = (np.asarray(a, dtype=np.float32) for a in X)
        return (torch.from_numpy(((hi_map - self.map_mu) / self.map_sd)[:, None]),
                torch.from_numpy((hi_seq - self.seq_mu) / self.seq_sd),
                torch.from_numpy((hi_points - self.pt_mu) / self.pt_sd))
    def _lr_at(self, epoch):
        # linear warm-up from lr/10 to lr over the warm-up epochs, then exponential decay
        if epoch < self.warmup_epochs:
            return self.lr * (0.1 + 0.9 * epoch / max(1, self.warmup_epochs - 1))
        return self.lr * self.decay ** (epoch - self.warmup_epochs + 1)
    def fit(self, X, y, X_val, y_val):
        if self.seed is not None:
            torch.manual_seed(self.seed)
        y, y_val = np.asarray(y, dtype=np.float32), np.asarray(y_val, dtype=np.float32)
        # normalization statistics (inputs and target) come from the training split only
        self._fit_scalers(*(np.asarray(a, dtype=np.float32) for a in X))
        self.y_mu, self.y_sd = y.mean(), y.std() + 1e-8
        m_t, s_t, p_t = self._to_tensors(X)
        mv_t, sv_t, pv_t = self._to_tensors(X_val)
        y_t = torch.from_numpy((y - self.y_mu) / self.y_sd).view(-1, 1)
        yv_t = torch.from_numpy((y_val - self.y_mu) / self.y_sd).view(-1, 1)
        self.model = LiuMultiModalNet(n_points=p_t.shape[1], seq_channels=s_t.shape[1])
        self.n_parameters = count_parameters(self.model)
        if self.verbose:
            print(f"    trainable parameters: {self.n_parameters:,} (paper: ~2.9M); train={len(y_t)} val={len(yv_t)}")
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        criterion, n = nn.MSELoss(), len(y_t)
        self.history, best_val, best_state = [], float('inf'), None
        for epoch in range(self.epochs):
            lr = self._lr_at(epoch)
            for g in optimizer.param_groups: g['lr'] = lr
            self.model.train()
            train_loss, seen = 0.0, 0
            for batch in torch.randperm(n).split(self.batch_size):
                if len(batch) < 2: continue  # batch norm needs more than one sample
                optimizer.zero_grad()
                loss = criterion(self.model(m_t[batch], s_t[batch], p_t[batch]), y_t[batch])
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(batch); seen += len(batch)
            self.model.eval()
            with torch.no_grad():
                val_loss = criterion(self.model(mv_t, sv_t, pv_t), yv_t).item()
            train_loss /= max(1, seen)
            self.history.append({'epoch': epoch + 1, 'lr': lr, 'train_loss': train_loss, 'val_loss': val_loss})
            if val_loss < best_val:  # keep the weights with the lowest fixed-validation loss
                best_val, self.best_epoch = val_loss, epoch + 1
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            if self.verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
                print(f"    epoch {epoch + 1}/{self.epochs} lr={lr:.2e} train_mse={train_loss:.4f} val_mse={val_loss:.4f} (standardized targets)")
        self.model.load_state_dict(best_state)
        if self.verbose:
            print(f"    restored best epoch {self.best_epoch} (val_mse={best_val:.4f})")
    def predict(self, X):
        m_t, s_t, p_t = self._to_tensors(X)
        self.model.eval()
        with torch.no_grad(): out = self.model(m_t, s_t, p_t).numpy().flatten()
        return out * self.y_sd + self.y_mu

class SOHModelZoo:
    def __init__(self, model_type='multi-modal', **liu_options):
        """liu_options (epochs, batch_size, lr, warmup_epochs, decay, seed, verbose) apply to 'liu_baseline' only."""
        if liu_options and model_type != 'liu_baseline':
            raise ValueError(f"{sorted(liu_options)} are only supported for 'liu_baseline'")
        self.model_type = model_type
        self.model = None
        if model_type == 'liu_baseline':
            self.trainer = LiuTrainer(**liu_options)
    def train(self, X, y, X_val=None, y_val=None):
        if self.model_type == 'liu_baseline':
            if X_val is None or y_val is None:
                raise ValueError("'liu_baseline' needs an explicit fixed validation set (X_val, y_val); split by vehicle before training")
            self.trainer.fit(X, y, X_val, y_val)
        elif self.model_type == 'SVR':
            self.model = SVR(kernel='rbf', C=1.0, epsilon=0.01).fit(X, y)
        elif self.model_type == 'RFR':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)
        elif self.model_type == 'GPR':
            kernel = C(1.0, (1e-3, 1e3)) * RBF(10, (1e-2, 1e2))
            self.model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=42).fit(X, y)
        elif self.model_type == 'multi-modal':
            point_feat, seq_feat = X
            p_tensor, s_tensor, y_tensor = torch.FloatTensor(point_feat), torch.FloatTensor(seq_feat), torch.FloatTensor(y).view(-1, 1)
            self.model = MultiModalFusionNet(p_tensor.shape[1], s_tensor.shape[2])
            optimizer = optim.Adam(self.model.parameters(), lr=0.001)
            criterion = nn.MSELoss()
            self.model.train()
            for epoch in range(100):
                optimizer.zero_grad()
                loss = criterion(self.model(p_tensor, s_tensor), y_tensor)
                loss.backward()
                optimizer.step()
        else: raise ValueError(f"Unsupported model type: {self.model_type}")
    def predict(self, X):
        if self.model_type == 'liu_baseline':
            return self.trainer.predict(X)
        if self.model_type == 'multi-modal':
            p_tensor, s_tensor = torch.FloatTensor(X[0]), torch.FloatTensor(X[1])
            self.model.eval()
            with torch.no_grad(): return self.model(p_tensor, s_tensor).numpy().flatten()
        return self.model.predict(X)
