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


class ConvFeatureBranch(nn.Module):
    """Plain convolutional feature extractor used by the CNN comparison."""
    def __init__(self, dim, in_channels, widths, kernel):
        super().__init__()
        conv = SamePadConv
        batch_norm = nn.BatchNorm2d if dim == 2 else nn.BatchNorm1d
        pool = nn.MaxPool2d if dim == 2 else nn.MaxPool1d
        layers = [
            conv(dim, in_channels, widths[0], kernel, 2),
            batch_norm(widths[0]),
            nn.ReLU(),
            pool(3, 2, 1),
        ]
        previous_width = widths[0]
        for width in widths[1:]:
            layers.extend((
                conv(dim, previous_width, width, kernel, 2),
                batch_norm(width),
                nn.ReLU(),
                conv(dim, width, width, kernel),
                batch_norm(width),
                nn.ReLU(),
            ))
            previous_width = width
        adaptive_pool = nn.AdaptiveAvgPool2d if dim == 2 else nn.AdaptiveAvgPool1d
        self.network = nn.Sequential(
            *layers,
            adaptive_pool(1),
            nn.Flatten(),
            nn.Linear(previous_width, 32),
            nn.ReLU(),
        )

    def forward(self, inputs):
        return self.network(inputs)


class LiuAblationNet(nn.Module):
    """Selectable approximations of the paper's modality and backbone comparisons."""
    CONFIGURATIONS = {
        'liu-1-modality': (False, False, 'resnet'),
        'liu-2-modalities': (False, True, 'resnet'),
        'liu-cnn': (True, True, 'cnn'),
        'liu-rnn': (True, True, 'rnn'),
        'liu-lstm': (True, True, 'lstm'),
        'liu-fnn': (True, True, 'fnn'),
    }

    def __init__(self, model_type, n_points, seq_channels, seq_length):
        super().__init__()
        has_map, has_sequence, sequence_mode = self.CONFIGURATIONS[model_type]
        self.has_map = has_map
        self.has_sequence = has_sequence
        self.point_branch = nn.Sequential(
            nn.Linear(n_points, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
        )

        branch_dimensions = [32]
        if has_map:
            if model_type == 'liu-cnn':
                self.map_branch = ConvFeatureBranch(
                    2, 1, (16, 32, 64), kernel=5
                )
            else:
                self.map_branch = ResNetBranch(
                    2, 1, LiuMultiModalNet.MAP_WIDTHS, 5, (128, 64, 32)
                )
            branch_dimensions.append(32)

        if has_sequence:
            if sequence_mode == 'resnet':
                self.sequence_branch = ResNetBranch(
                    1,
                    seq_channels,
                    LiuMultiModalNet.SEQ_WIDTHS,
                    LiuMultiModalNet.SEQ_KERNEL,
                    (128, 64, 32),
                )
            elif sequence_mode == 'cnn':
                self.sequence_branch = ConvFeatureBranch(
                    1, seq_channels, (16, 32, 64), kernel=30
                )
            elif sequence_mode in ('rnn', 'lstm'):
                recurrent_layer = nn.RNN if sequence_mode == 'rnn' else nn.LSTM
                self.recurrent_layer = recurrent_layer(
                    input_size=seq_channels,
                    hidden_size=128,
                    batch_first=True,
                )
                self.sequence_projection = nn.Sequential(
                    nn.Linear(128, 32), nn.ReLU()
                )
            else:
                self.sequence_branch = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(seq_channels * seq_length, 128),
                    nn.ReLU(),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                )
            branch_dimensions.append(32)

        if len(branch_dimensions) == 1:
            self.fusion = nn.Linear(32, 1)
        else:
            self.fusion = nn.Sequential(
                nn.Linear(sum(branch_dimensions), 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
        self.sequence_mode = sequence_mode

    def forward(self, hi_map, hi_seq, hi_points):
        embeddings = [self.point_branch(hi_points)]
        if self.has_map:
            embeddings.append(self.map_branch(hi_map))
        if self.has_sequence:
            if self.sequence_mode in ('rnn', 'lstm'):
                recurrent_output = self.recurrent_layer(hi_seq.transpose(1, 2))
                hidden_state = recurrent_output[1][0] if self.sequence_mode == 'lstm' else recurrent_output[1]
                embeddings.append(self.sequence_projection(hidden_state[-1]))
            else:
                embeddings.append(self.sequence_branch(hi_seq))
        return self.fusion(torch.cat(embeddings, dim=1))


LIU_ABLATION_TYPES = tuple(LiuAblationNet.CONFIGURATIONS)
LIU_MODEL_TYPES = ('liu-multi-modal', *LIU_ABLATION_TYPES)


class SOHModelZoo:
    def __init__(self, model_type='multi-modal', seed=None, **liu_options):
        """Liu training options apply to the Liu model and comparison variants."""
        if liu_options and model_type not in LIU_MODEL_TYPES:
            raise ValueError(f"{sorted(liu_options)} are only supported for Liu models")
        self.model_type = model_type
        self.model = None
        self.epochs = liu_options.get('epochs', 100)
        self.batch_size = liu_options.get('batch_size', 64)
        self.lr = liu_options.get('lr', 1e-3)
        self.warmup_epochs = liu_options.get('warmup_epochs', 10)
        self.decay = liu_options.get('decay', 0.95)
        self.seed = seed
        self.verbose = liu_options.get('verbose', True)
        if set(liu_options) - {'epochs', 'batch_size', 'lr', 'warmup_epochs', 'decay', 'seed', 'verbose'}:
            raise TypeError(f"Unexpected Liu options: {sorted(set(liu_options) - {'epochs', 'batch_size', 'lr', 'warmup_epochs', 'decay', 'seed', 'verbose'})}")

    def _liu_tensors(self, inputs):
        """Normalize Liu inputs with training-set statistics and convert them to tensors."""
        voltage_map, feature_sequence, point_features = (
            np.asarray(array, dtype=np.float32) for array in inputs
        )
        return (
            torch.from_numpy(((voltage_map - self.map_mu) / self.map_sd)[:, None]),
            torch.from_numpy((feature_sequence - self.seq_mu) / self.seq_sd),
            torch.from_numpy((point_features - self.pt_mu) / self.pt_sd),
        )

    def _learning_rate(self, epoch):
        """Warm up the learning rate, then decay it exponentially."""
        if epoch < self.warmup_epochs:
            return self.lr * (0.1 + 0.9 * epoch / max(1, self.warmup_epochs - 1))
        return self.lr * self.decay ** (epoch - self.warmup_epochs + 1)

    def _prepare_liu_data(self, train_inputs, train_targets):
        """Fit train-only normalization and return normalized training tensors."""
        train_map, train_sequence, train_points = (
            np.asarray(array, dtype=np.float32) for array in train_inputs
        )
        train_targets = np.asarray(train_targets, dtype=np.float32)

        self.map_mu, self.map_sd = train_map.mean(), train_map.std() + 1e-8
        self.seq_mu = train_sequence.mean(axis=(0, 2), keepdims=True)
        self.seq_sd = train_sequence.std(axis=(0, 2), keepdims=True) + 1e-8
        self.pt_mu, self.pt_sd = train_points.mean(0), train_points.std(0) + 1e-8
        self.y_mu, self.y_sd = train_targets.mean(), train_targets.std() + 1e-8

        train_tensors = self._liu_tensors(train_inputs)
        train_target_tensor = torch.from_numpy(
            (train_targets - self.y_mu) / self.y_sd
        ).view(-1, 1)
        return train_tensors, train_target_tensor

    def _train_liu_epoch(
        self, training_tensors, target_tensor, training_indices, optimizer, loss_function
    ):
        """Update model weights over shuffled mini-batches and return mean training loss."""
        self.model.train()
        total_loss, sample_count = 0.0, 0
        shuffled_indices = training_indices[torch.randperm(len(training_indices))]
        for batch_indices in shuffled_indices.split(self.batch_size):
            if len(batch_indices) < 2:
                continue
            optimizer.zero_grad()
            predictions = self.model(*(tensor[batch_indices] for tensor in training_tensors))
            loss = loss_function(predictions, target_tensor[batch_indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_indices)
            sample_count += len(batch_indices)
        return total_loss / max(1, sample_count)

    def _evaluate_liu(self, inputs, target_tensor, validation_indices, loss_function):
        """Measure loss on this epoch's validation samples without changing weights."""
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(*(tensor[validation_indices] for tensor in inputs))
            return loss_function(predictions, target_tensor[validation_indices]).item()

    def _train_liu_model(self, train_inputs, train_targets):
        """Train Liu's network and restore the checkpoint with lowest validation loss."""
        if self.seed is not None:
            torch.manual_seed(self.seed)

        training_tensors, training_target_tensor = self._prepare_liu_data(
            train_inputs, train_targets
        )
        training_sample_count = len(training_target_tensor)
        if training_sample_count < 4:
            raise ValueError(
                f"{self.model_type} needs at least 4 training samples to create "
                "a training subset and a validation subset"
            )
        if self.epochs < 1:
            raise ValueError(f"{self.model_type} needs at least one training epoch")
        if self.model_type == 'liu-multi-modal':
            self.model = LiuMultiModalNet(
                n_points=training_tensors[2].shape[1],
                seq_channels=training_tensors[1].shape[1],
            )
        else:
            self.model = LiuAblationNet(
                model_type=self.model_type,
                n_points=training_tensors[2].shape[1],
                seq_channels=training_tensors[1].shape[1],
                seq_length=training_tensors[1].shape[2],
            )
        self.n_parameters = count_parameters(self.model)
        if self.verbose:
            parameter_note = (
                "paper M0 is approximately 2.9M parameters"
                if self.model_type == 'liu-multi-modal'
                else "comparison-variant layer widths are approximate"
            )
            print(
                f"    trainable parameters: {self.n_parameters:,}; {parameter_note}; "
                f"training samples={training_sample_count}"
            )

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        loss_function = nn.MSELoss()
        self.history = []
        best_validation_loss = float('inf')
        best_model_state = None
        self.best_epoch = None
        validation_sample_count = max(1, round(0.2 * training_sample_count))

        for epoch in range(self.epochs):
            learning_rate = self._learning_rate(epoch)
            for group in optimizer.param_groups:
                group['lr'] = learning_rate

            # The paper draws a fresh 20% validation subset from training data each epoch.
            shuffled_indices = torch.randperm(training_sample_count)
            validation_indices = shuffled_indices[:validation_sample_count]
            training_indices = shuffled_indices[validation_sample_count:]
            training_loss = self._train_liu_epoch(
                training_tensors,
                training_target_tensor,
                training_indices,
                optimizer,
                loss_function,
            )
            validation_loss = self._evaluate_liu(
                training_tensors,
                training_target_tensor,
                validation_indices,
                loss_function,
            )
            self.history.append({
                'epoch': epoch + 1,
                'lr': learning_rate,
                'train_loss': training_loss,
                'val_loss': validation_loss,
            })

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                self.best_epoch = epoch + 1
                best_model_state = {
                    name: tensor.clone()
                    for name, tensor in self.model.state_dict().items()
                }

            if self.verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
                print(
                    f"    epoch {epoch + 1}/{self.epochs} lr={learning_rate:.2e} "
                    f"train_mse={training_loss:.4f} val_mse={validation_loss:.4f} "
                    "(standardized targets)"
                )

        self.model.load_state_dict(best_model_state)
        if self.verbose:
            print(
                f"    restored best epoch {self.best_epoch} "
                f"(val_mse={best_validation_loss:.4f})"
            )

    def train(self, X, y):
        if self.model_type == 'SVR':
            self.model = SVR(kernel='rbf', C=1.0, epsilon=0.01).fit(X, y)
        elif self.model_type == 'RFR':
            random_state = 42 if self.seed is None else self.seed
            self.model = RandomForestRegressor(
                n_estimators=100, random_state=random_state
            ).fit(X, y)
        elif self.model_type == 'GPR':
            kernel = C(1.0, (1e-3, 1e3)) * RBF(10, (1e-2, 1e2))
            random_state = 42 if self.seed is None else self.seed
            self.model = GaussianProcessRegressor(
                kernel=kernel,
                n_restarts_optimizer=10,
                random_state=random_state,
            ).fit(X, y)
        elif self.model_type == 'multi-modal':
            if self.seed is not None:
                torch.manual_seed(self.seed)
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
        elif self.model_type in LIU_MODEL_TYPES:
            self._train_liu_model(X, y)
        else: raise ValueError(f"Unsupported model type: {self.model_type}")
    def predict(self, X):
        if self.model_type == 'multi-modal':
            p_tensor, s_tensor = torch.FloatTensor(X[0]), torch.FloatTensor(X[1])
            self.model.eval()
            with torch.no_grad(): return self.model(p_tensor, s_tensor).numpy().flatten()
        if self.model_type in LIU_MODEL_TYPES:
            map_tensor, sequence_tensor, points_tensor = self._liu_tensors(X)
            self.model.eval()
            with torch.no_grad():
                normalized_predictions = self.model(
                    map_tensor, sequence_tensor, points_tensor
                ).numpy().flatten()
            return normalized_predictions * self.y_sd + self.y_mu
        return self.model.predict(X)
