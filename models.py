import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TextCNN_block1(nn.Module):
    def __init__(self, embedding_size_DLM1, n_filters, filter_sizes, output_dim, dropout):
        super(TextCNN_block1, self).__init__()

        self.convs1 = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_size_DLM1,
                out_channels=n_filters,
                kernel_size=fs,
                padding='same'
            )
            for fs in filter_sizes
        ])

        self.flat_dim = n_filters * len(filter_sizes) * 16

        self.dropout1 = nn.Dropout(dropout)
        self.Mish1 = nn.Mish()

        self.fc = nn.Sequential(
            nn.Linear(self.flat_dim, 32),
            nn.Mish(),
            nn.Dropout(dropout),
            nn.Linear(32, 8),
            nn.Mish(),
            nn.Linear(8, output_dim)
        )

    def forward(self, x, mode=None):
        x = x.permute(0, 2, 1)

        conved = [self.Mish1(conv(x)) for conv in self.convs1]

        pooled = [
            F.max_pool1d(conv, math.ceil(conv.shape[2] / 16))
            for conv in conved
        ]

        flatten = [p.contiguous().view(p.size(0), -1) for p in pooled]

        cat = self.dropout1(torch.cat(flatten, dim=1))

        residue_feat = torch.cat(pooled, dim=1)
        residue_feat = residue_feat.permute(0, 2, 1)

        if mode == "feature":
            return cat

        if mode == "both":
            return residue_feat, cat

        return self.fc(cat), cat


class TextCNN(nn.Module):
    def __init__(self, input_dim, sequence_length):
        super(TextCNN, self).__init__()
        self.block = TextCNN_block1(
            embedding_size_DLM1=input_dim,
            n_filters=128,
            filter_sizes=[3, 5, 7, 9],
            output_dim=1,
            dropout=0.3
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mode=None):
        if mode is not None:
            return self.block(x, mode=mode)
        output, _ = self.block(x)
        return self.sigmoid(output)




class CNN(nn.Module):
    def __init__(self, input_dim, sequence_length):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv1d(input_dim, 512, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.dropout1 = nn.Dropout(0.3)

        self.conv2 = nn.Conv1d(512, 256, kernel_size=3, padding=1)
        self.dropout2 = nn.Dropout(0.3)

        self.conv3 = nn.Conv1d(256, 128, kernel_size=3, padding=1)
        self.dropout3 = nn.Dropout(0.3)

        self.flat_dim = 128 * (sequence_length // 8)

        self.fc1 = nn.Linear(self.flat_dim, 128)
        self.dropout4 = nn.Dropout(0.3)

        self.fc2 = nn.Linear(128, 2)

        self.feat_dim = 128
        self.residue_dim = 128

    def forward(self, x, mode=None):

        x = x.permute(0, 2, 1)

        x = self.pool(self.relu(self.conv1(x)))
        x = self.dropout1(x)

        x = self.pool(self.relu(self.conv2(x)))
        x = self.dropout2(x)

        x = self.pool(self.relu(self.conv3(x)))
        x = self.dropout3(x)

        residue_feat = x.permute(0, 2, 1)

        x = x.reshape(x.size(0), -1)
        sequence_feat = self.relu(self.fc1(x))
        sequence_feat = self.dropout4(sequence_feat)

        if mode == "feature":
            return sequence_feat

        if mode == "both":
            return residue_feat, sequence_feat

        return self.fc2(sequence_feat)


class CNN_SpliceBERT(nn.Module):
    def __init__(self, input_dim, sequence_length):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 512, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.dropout1 = nn.Dropout(0.3)
        self.conv2 = nn.Conv1d(512, 256, kernel_size=3, padding=1)
        self.dropout2 = nn.Dropout(0.3)
        self.flat_dim = 256 * (sequence_length // 4)
        self.fc1 = nn.Linear(self.flat_dim, 256)
        self.dropout3 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 1)

    def forward(self, x, mode="train"):
        x = x.permute(0, 2, 1)
        x = self.pool(self.relu(self.conv1(x)))
        x = self.dropout1(x)
        x = self.pool(self.relu(self.conv2(x)))
        x = self.dropout2(x)

        residue_feat = x.permute(0, 2, 1)
        x = x.view(x.size(0), -1)
        sequence_feat = self.relu(self.fc1(x))
        sequence_feat = self.dropout3(sequence_feat)

        if mode == "feature":
            return sequence_feat
        if mode == "both":
            return residue_feat, sequence_feat
        logits = self.fc2(sequence_feat)
        return torch.sigmoid(logits)

class GateFusion_MLP_5floder_new(nn.Module):
    def __init__(self, evo2_dim=128, splice_dim=256, gpn_dim=8192):
        super().__init__()
        self.evo2_proj = nn.Sequential(
            nn.Linear(evo2_dim, 128),
            nn.Mish(),
            nn.LayerNorm(128)
        )

        self.splice_proj = nn.Sequential(
            nn.Linear(splice_dim, 128),
            nn.Mish(),
            nn.LayerNorm(128)
        )

        self.gpn_proj = nn.Sequential(
            nn.Linear(gpn_dim, 128),
            nn.Mish(),
            nn.LayerNorm(128)
        )

        self.gate = nn.Sequential(
            nn.Linear(128 * 3, 128),
            nn.Mish(),
            nn.Linear(128, 3)
        )

        self.mlp = nn.Sequential(
            nn.Linear(128, 1),
        )

    def forward(self, x_evo2, x_splice, x_gpn):
        h1 = self.evo2_proj(x_evo2)
        h2 = self.splice_proj(x_splice)
        h3 = self.gpn_proj(x_gpn)

        gate_input = torch.cat([h1, h2, h3], dim=-1)
        weights = F.softmax(self.gate(gate_input), dim=-1)

        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]
        w3 = weights[:, 2:3]

        fused = w1 * h1 + w2 * h2 + w3 * h3
        logit = self.mlp(fused)
        return logit, fused

class GateFusion_MLP_earlystop(nn.Module):
    def __init__(self):
        super().__init__()

        self.alpha_proj = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.LayerNorm(128)
        )

        self.splice_proj = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.LayerNorm(128)
        )

        self.gpn_proj = nn.Sequential(
            nn.Linear(8192, 128),
            nn.ReLU(),
            nn.LayerNorm(128)
        )

        self.gate = nn.Sequential(
            nn.Linear(128 * 3, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )

        self.mlp = nn.Sequential(
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)
        )

    def forward(self, x_alpha, x_splice, x_gpn):
        h1 = self.alpha_proj(x_alpha)
        h2 = self.splice_proj(x_splice)
        h3 = self.gpn_proj(x_gpn)

        gate_input = torch.cat([h1, h2, h3], dim=-1)
        weights = F.softmax(self.gate(gate_input), dim=-1)

        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]
        w3 = weights[:, 2:3]

        fused = w1 * h1 + w2 * h2 + w3 * h3

        logit = self.mlp(fused)

        return logit, fused


class GateFusion_MLP_5floder(nn.Module):


    def __init__(
        self,
        evo2_dim=128,
        splice_dim=256,
        gpn_dim=8192,
        gate_bias_init=None,
        fixed_gate_weights=None,
        gate_prior=None,
        gate_penalty_lambda=0.0,
    ):
        super().__init__()

        self.evo2_proj = nn.Sequential(
            nn.Linear(evo2_dim, 128),
            nn.Mish(),
            nn.LayerNorm(128)
        )

        self.splice_proj = nn.Sequential(
            nn.Linear(splice_dim, 128),
            nn.Mish(),
            nn.LayerNorm(128)
        )

        self.gpn_proj = nn.Sequential(
            nn.Linear(gpn_dim, 128),
            nn.Mish(),
            nn.LayerNorm(128)
        )

        self.gate = nn.Sequential(
            nn.Linear(128 * 3, 128),
            nn.Mish(),
            nn.Linear(128, 3)
        )

        self.mlp = nn.Sequential(
            nn.Linear(128, 1),
        )

        if gate_bias_init is not None:
            init = torch.as_tensor(list(gate_bias_init), dtype=torch.float32).view(-1)
            if init.numel() != 3:
                raise ValueError("gate_bias_init must be a sequence of length 3 [evo2, splice, gpn]")
            with torch.no_grad():
                self.gate[-1].bias.copy_(init.to(self.gate[-1].bias.dtype))

        self.register_buffer("fixed_gate_weights", None)
        if fixed_gate_weights is not None:
            w = torch.as_tensor(list(fixed_gate_weights), dtype=torch.float32).view(-1)
            if w.numel() != 3:
                raise ValueError("fixed_gate_weights must be a sequence of length 3 [evo2, splice, gpn]")
            if (w < 0).any():
                raise ValueError("fixed_gate_weights must not contain negative values")
            if w.sum() <= 0:
                raise ValueError("the sum of fixed_gate_weights must be greater than 0")
            self.fixed_gate_weights = (w / w.sum()).view(1, 3)

        self.gate_penalty_lambda = float(gate_penalty_lambda)
        self.register_buffer("gate_prior", None)
        if gate_prior is not None:
            p = torch.as_tensor(list(gate_prior), dtype=torch.float32).view(-1)
            if p.numel() != 3:
                raise ValueError("gate_prior must be a sequence of length 3 [evo2, splice, gpn]")
            if (p < 0).any():
                raise ValueError("gate_prior must not contain negative values")
            if p.sum() <= 0:
                raise ValueError("the sum of gate_prior must be greater than 0")
            self.gate_prior = (p / p.sum()).view(1, 3)

        self.aux_loss = torch.zeros(())

    def forward(self, x_evo2, x_splice, x_gpn, return_weights=False):
        h1 = self.evo2_proj(x_evo2)
        h2 = self.splice_proj(x_splice)
        h3 = self.gpn_proj(x_gpn)

        if self.fixed_gate_weights is not None:
            weights = self.fixed_gate_weights.expand(h1.size(0), 3)
        else:
            gate_input = torch.cat([h1, h2, h3], dim=-1)
            weights = F.softmax(self.gate(gate_input), dim=-1)

        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]
        w3 = weights[:, 2:3]

        fused = w1 * h1 + w2 * h2 + w3 * h3
        logit = self.mlp(fused)

        self.last_gate_weights = weights

        if self.gate_prior is not None and self.gate_penalty_lambda > 0:
            prior = self.gate_prior.to(device=weights.device, dtype=weights.dtype)
            self.aux_loss = self.gate_penalty_lambda * ((weights - prior) ** 2).sum(dim=-1).mean()
        else:
            self.aux_loss = torch.zeros((), device=weights.device, dtype=weights.dtype)

        if return_weights:
            return logit, fused, weights
        return logit, fused

class GateFusion(nn.Module):
    def __init__(self):
        super().__init__()

        self.alpha_proj = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.LayerNorm(128)
        )

        self.splice_proj = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.LayerNorm(128)
        )

        self.gpn_proj = nn.Sequential(
            nn.Linear(8192, 128),
            nn.ReLU(),
            nn.LayerNorm(128)
        )

        self.gate = nn.Sequential(
            nn.Linear(128 * 3, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )

    def forward(self, x_alpha, x_splice, x_gpn):
        h1 = self.alpha_proj(x_alpha)
        h2 = self.splice_proj(x_splice)
        h3 = self.gpn_proj(x_gpn)

        gate_input = torch.cat([h1, h2, h3], dim=-1)
        weights = F.softmax(self.gate(gate_input), dim=-1)

        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]
        w3 = weights[:, 2:3]

        fused = w1 * h1 + w2 * h2 + w3 * h3
        return fused


class MLPClassifier(nn.Module):
    def __init__(self, in_dim=128):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        return self.mlp(x)




class GateFusion_MLP_try(nn.Module):
    def __init__(self):
        super().__init__()

        self.alpha_proj = nn.Sequential(
            nn.Linear(2048, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.LayerNorm(128)
        )

        self.splice_proj = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.LayerNorm(128)
        )

        self.gpn_proj = nn.Sequential(
            nn.Linear(8192, 1024),
            nn.GELU(),
            nn.LayerNorm(1024),
            nn.Linear(1024, 128),
            nn.GELU(),
            nn.LayerNorm(128)
        )

        self.gate = nn.Sequential(
            nn.Linear(128 * 3, 64),
            nn.GELU(),
            nn.Linear(64, 3)
        )

        self.mlp = nn.Sequential(
            nn.Linear(128, 1),
        )

    def forward(self, x_alpha, x_splice, x_gpn):
        h1 = self.alpha_proj(x_alpha)
        h2 = self.splice_proj(x_splice)
        h3 = self.gpn_proj(x_gpn)

        gate_input = torch.cat([h1, h2, h3], dim=-1)
        weights = F.softmax(self.gate(gate_input), dim=-1)

        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]
        w3 = weights[:, 2:3]

        fused = w1 * h1 + w2 * h2 + w3 * h3
        logit = self.mlp(fused)
        return logit, fused


class TokenCNNEncoder(nn.Module):


    def __init__(
            self,
            dim=1536,
            hidden_dim=256,
            out_dim=256,
            num_conv_layers=2,
            dropout=0.1,

    ):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )

        conv_blocks = []
        for _ in range(num_conv_layers):
            conv_blocks.append(
                nn.Sequential(
                    nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                    nn.BatchNorm1d(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout)
                )
            )

        self.conv = nn.Sequential(*conv_blocks)

        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 2, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):

        x = self.input_proj(x)
        x = x.transpose(1, 2)
        x = self.conv(x)

        mean_pool = x.mean(dim=-1)
        max_pool = x.max(dim=-1).values

        h = torch.cat([mean_pool, max_pool], dim=-1)
        h = self.out(h)

        return h


class TextCNNEncoder(nn.Module):


    def __init__(self, dim, out_channels=128, kernel_sizes=None, dropout=0.30):
        super().__init__()

        if kernel_sizes is None:
            kernel_sizes = [3, 5, 7]

        self.kernel_sizes = kernel_sizes

        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=dim,
                out_channels=out_channels,
                kernel_size=k,
                padding=k // 2,
            )
            for k in kernel_sizes
        ])

        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        self.output_dim = out_channels * len(kernel_sizes)

    def forward(self, x):
        x = x.permute(0, 2, 1)

        conv_outputs = []

        for conv in self.convs:
            h = conv(x)
            h = self.activation(h)
            h = torch.max(h, dim=2).values
            conv_outputs.append(h)

        z = torch.cat(conv_outputs, dim=1)
        z = self.dropout(z)

        return z