import torch
import torch.nn as nn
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

class SOHModelZoo:
    def __init__(self, model_type='multi-modal'):
        self.model_type = model_type
        self.model = None
    def train(self, X, y):
        if self.model_type == 'SVR':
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
        if self.model_type == 'multi-modal':
            p_tensor, s_tensor = torch.FloatTensor(X[0]), torch.FloatTensor(X[1])
            self.model.eval()
            with torch.no_grad(): return self.model(p_tensor, s_tensor).numpy().flatten()
        return self.model.predict(X)
