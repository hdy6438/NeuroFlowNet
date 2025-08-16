import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalAffineCoupling1d(nn.Module):
    """
    1D Conditional Affine Coupling Layer with optional multi-head self-attention.
    Splits channels into two halves and transforms one half conditioned on the other and context.
    """

    def __init__(self, in_channels, hidden_channels, context_channels, attn_heads=4):
        super().__init__()
        self.half_channels = in_channels // 2

        # initial conv to combine half channels + context
        self.conv1 = nn.Conv1d(self.half_channels + context_channels,
                               hidden_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1)
        # multi-head attention over temporal dimension
        self.attn = nn.MultiheadAttention(embed_dim=hidden_channels,
                                          num_heads=attn_heads,
                                          batch_first=True)
        # final conv to produce scale and shift
        self.conv3 = nn.Conv1d(hidden_channels,
                               2 * self.half_channels, kernel_size=3, padding=1)

    def forward(self, x, context):
        x_a, x_b = x[:, :self.half_channels], x[:, self.half_channels:]
        h = torch.cat([x_a, context], dim=1)
        h = F.relu(self.conv1(h))
        h = F.relu(self.conv2(h))

        # attention expects [B, L, H]
        h_t = h.permute(0, 2, 1)
        attn_out, _ = self.attn(h_t, h_t, h_t)
        h = attn_out.permute(0, 2, 1)

        h = self.conv3(h)
        shift, log_scale = h.chunk(2, dim=1)
        shift = torch.tanh(shift) * 10.0
        log_scale = torch.clamp(log_scale, -5.0, 5.0)
        z_b = (x_b + shift) * torch.exp(log_scale)
        z = torch.cat([x_a, z_b], dim=1)
        log_det = log_scale.reshape(x.size(0), -1).sum(-1)
        return z, log_det

    def inverse(self, z, context):
        z_a, z_b = z[:, :self.half_channels], z[:, self.half_channels:]
        h = torch.cat([z_a, context], dim=1)
        h = F.relu(self.conv1(h))
        h = F.relu(self.conv2(h))

        h_t = h.permute(0, 2, 1)
        attn_out, _ = self.attn(h_t, h_t, h_t)
        h = attn_out.permute(0, 2, 1)

        h = self.conv3(h)
        shift, log_scale = h.chunk(2, dim=1)
        shift = torch.tanh(shift) * 10.0
        log_scale = torch.clamp(log_scale, -5.0, 5.0)
        x_b = z_b * torch.exp(-log_scale) - shift
        return torch.cat([z_a, x_b], dim=1)


class FlowStep(nn.Module):
    """
    Single flow step: invertible 1x1 conv + conditional affine coupling.
    """

    def __init__(self, channels, hidden_channels, context_channels, attn_heads=4):
        super().__init__()
        # use torch.linalg.qr for orthonormal init
        q, _ = torch.linalg.qr(torch.randn(channels, channels), mode='reduced')
        self.weight = nn.Parameter(q)
        self.affine = ConditionalAffineCoupling1d(channels,
                                                  hidden_channels,
                                                  context_channels,
                                                  attn_heads)

    def forward(self, x, context):
        B, C, L = x.shape
        x = F.conv1d(x, self.weight.unsqueeze(-1))
        log_det_conv = L * torch.slogdet(self.weight)[1]
        z, log_det_affine = self.affine(x, context)
        return z, log_det_conv + log_det_affine

    def inverse(self, z, context):
        x = self.affine.inverse(z, context)
        inv_w = torch.inverse(self.weight)
        return F.conv1d(x, inv_w.unsqueeze(-1))


class ScaleBlock(nn.Module):
    """
    One scale in multi-scale flow: multiple flow steps + channel splitting.
    """

    def __init__(self, channels, split_channels, hidden_channels,
                 context_channels, n_steps, attn_heads):
        super().__init__()
        self.steps = nn.ModuleList([
            FlowStep(channels, hidden_channels,
                     context_channels, attn_heads)
            for _ in range(n_steps)
        ])
        self.split_channels = split_channels

    def forward(self, x, context):
        log_det = 0
        out = x
        for step in self.steps:
            out, ld = step(out, context)
            log_det += ld
        # split first split_channels as latent, rest as next input
        z_part, out_next = out[:, :self.split_channels], out[:, self.split_channels:]
        return out_next, z_part, log_det

    def inverse(self, out_next, z_part, context):
        out = torch.cat([z_part, out_next], dim=1)
        for step in reversed(self.steps):
            out = step.inverse(out, context)
        return out


class MultiScaleConditionalFlow(nn.Module):
    """
    Multi-scale conditional flow model for cross-modal generation.
    """

    def __init__(self, in_channels, out_channels,
                 hidden_channels, n_steps_per_scale,
                 n_scales, attn_heads=4):
        super().__init__()
        assert out_channels % (2 ** n_scales) == 0, (
            "out_channels must be divisible by 2^n_scales")
        self.scales = nn.ModuleList()
        channels = out_channels
        for _ in range(n_scales):
            split = channels // 2
            self.scales.append(
                ScaleBlock(channels, split,
                           hidden_channels, in_channels,
                           n_steps_per_scale, attn_heads)
            )
            channels = split

    def forward(self, x2, context):
        log_det_total = 0
        z_parts = []
        out = x2
        for scale in self.scales:
            out, z_part, ld = scale(out, context)
            log_det_total += ld
            z_parts.append(z_part)
        z_parts.append(out)
        z = torch.cat(z_parts, dim=1)
        # use math.log for scalar
        log_pz = -0.5 * ((z ** 2 + math.log(2 * math.pi)).sum(dim=[1, 2]))
        return log_pz + log_det_total

    def sample(self, context, eps=None):
        B, _, L = context.shape
        # figure latent dims
        latent_dims = [s.split_channels for s in self.scales] + [self.scales[-1].split_channels]
        total = sum(latent_dims)
        if eps is None:
            eps = torch.randn(B, total, L, device=context.device)
        parts = torch.split(eps, latent_dims, dim=1)
        out_next = parts[-1]
        for scale, z_part in zip(reversed(self.scales), reversed(parts[:-1])):
            out_next = scale.inverse(out_next, z_part, context)
        return out_next


if __name__ == '__main__':
    B, C1, C2, L = 4, 3, 8, 160
    x1 = torch.randn(B, C1, L) # sEEG
    x2 = torch.randn(B, C2, L) # iEEG
    model = MultiScaleConditionalFlow(
        in_channels=C1, out_channels=C2,
        hidden_channels=64,
        n_steps_per_scale=4,
        n_scales=2,
        attn_heads=4,
    )
    log_prob = model(x2, x1)
    loss = -log_prob.mean()
    loss.backward()
    samples = model.sample(x1)
    print(samples.shape)  # (B, C2, L)
