import numpy as np
import torch
import torch.nn as nn


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half  = self.dim // 2
        freqs = torch.exp(-torch.arange(half, device=t.device) * (np.log(10000) / (half - 1)))
        args  = t[:, None].float() * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x).view(B, C, H * W).transpose(1, 2)
        h, _ = self.attn(h, h, h)
        return x + h.transpose(1, 2).view(B, C, H, W)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim):
        super().__init__()
        self.norm1    = nn.GroupNorm(8, in_ch)
        self.conv1    = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2    = nn.GroupNorm(8, out_ch)
        self.conv2    = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, 2 * out_ch)  # → scale + shift
        self.skip     = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act      = nn.SiLU()

    def forward(self, x, emb):
        h = self.conv1(self.act(self.norm1(x)))
        scale, shift = self.emb_proj(self.act(emb)).chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale.view(-1, h.shape[1], 1, 1)) + shift.view(-1, h.shape[1], 1, 1)
        h = self.conv2(self.act(h))
        return h + self.skip(x)


class CrossAttentionBlock(nn.Module):
    """
    Cross-attention block for class conditioning.

    Query: spatial feature map (B, C, H, W) flattened to (B, H*W, C).
    Key/Value: class context (B, 1, context_dim).
    Output is added back to the input (residual connection).
    """

    def __init__(self, channels, context_dim, num_heads=4):
        super().__init__()
        self.norm   = nn.GroupNorm(8, channels)
        self.to_q   = nn.Linear(channels, channels, bias=False)
        self.to_kv  = nn.Linear(context_dim, 2 * channels, bias=False)
        self.attn   = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.proj   = nn.Linear(channels, channels)

    def forward(self, x, context):
        B, C, H, W = x.shape
        h       = self.norm(x).view(B, C, H * W).transpose(1, 2)  # (B, HW, C)
        q       = self.to_q(h)
        k, v    = self.to_kv(context).chunk(2, dim=-1)             # (B, 1, C) each
        out, _  = self.attn(q, k, v)
        out     = self.proj(out).transpose(1, 2).view(B, C, H, W)
        return x + out


class LatentUNet(nn.Module):
    """
    U-Net denoiser for the latent diffusion model with classifier-free guidance support.

    channel_mult: number of resolution levels and channel widths per level.
    num_res_blocks: number of ResBlocks per encoder/decoder level.
    attn_levels: which encoder levels (0-indexed from finest) get self-attention.
                 The bottleneck always has attention.

    Galaxy10 config:
      LatentUNet(latent_channels=4, base_channels=128, channel_mult=(1, 2, 4),
                 num_res_blocks=2, time_emb_dim=256, num_classes=10, attn_levels=(0, 1))
    """

    def __init__(
        self,
        latent_channels=4,
        base_channels=128,
        channel_mult=(1, 2),
        num_res_blocks=1,
        time_emb_dim=256,
        num_classes=10,
        attn_levels=(0,),
    ):
        super().__init__()
        self.null_token   = num_classes
        self.num_res_blocks = num_res_blocks
        channels = [base_channels * m for m in channel_mult]

        self.time_emb  = SinusoidalEmbedding(time_emb_dim)
        self.class_emb = nn.Embedding(num_classes + 1, time_emb_dim)
        self.in_conv   = nn.Conv2d(latent_channels, channels[0], 3, padding=1)

        # Encoder path
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        in_ch = channels[0]
        for i, out_ch in enumerate(channels[:-1]):
            blocks = []
            for j in range(num_res_blocks):
                blocks.append(ResBlock(in_ch if j == 0 else out_ch, out_ch, time_emb_dim))
            blocks.append(AttentionBlock(out_ch) if i in attn_levels else nn.Identity())
            self.down_blocks.append(nn.ModuleList(blocks))
            self.downsamples.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))
            in_ch = out_ch

        # Bottleneck
        bot_ch = channels[-1]
        self.mid_res1 = ResBlock(in_ch, bot_ch, time_emb_dim)
        self.mid_attn = AttentionBlock(bot_ch)
        self.mid_res2 = ResBlock(bot_ch, bot_ch, time_emb_dim)

        # Decoder path
        self.upsamples = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        in_ch = bot_ch
        for i, skip_ch in reversed(list(enumerate(channels[:-1]))):
            self.upsamples.append(nn.ConvTranspose2d(in_ch, in_ch, 4, stride=2, padding=1))
            blocks = []
            for j in range(num_res_blocks):
                in_c = (in_ch + skip_ch) if j == 0 else skip_ch
                blocks.append(ResBlock(in_c, skip_ch, time_emb_dim))
            blocks.append(AttentionBlock(skip_ch) if i in attn_levels else nn.Identity())
            self.up_blocks.append(nn.ModuleList(blocks))
            in_ch = skip_ch

        self.out = nn.Sequential(
            nn.GroupNorm(8, in_ch), nn.SiLU(),
            nn.Conv2d(in_ch, latent_channels, 1),
        )

    def forward(self, x, t, c):
        emb = self.time_emb(t) + self.class_emb(c)
        h   = self.in_conv(x)

        skips = []
        for blocks, down in zip(self.down_blocks, self.downsamples):
            *res_blocks, attn = blocks
            for res in res_blocks:
                h = res(h, emb)
            h = attn(h)
            skips.append(h)
            h = down(h)

        h = self.mid_res1(h, emb)
        h = self.mid_attn(h)
        h = self.mid_res2(h, emb)

        for blocks, up, skip in zip(self.up_blocks, self.upsamples, reversed(skips)):
            h = up(h)
            h = torch.cat([h, skip], dim=1)
            *res_blocks, attn = blocks
            for res in res_blocks:
                h = res(h, emb)
            h = attn(h)

        return self.out(h)


class LatentUNetCA(nn.Module):
    """
    U-Net denoiser with separate time (AdaGN) and class (cross-attention) conditioning.

    Time embedding modulates each ResBlock via AdaGN (scale + shift after GroupNorm).
    Class embedding enters via cross-attention at every encoder/decoder level and in
    the bottleneck — giving the network independent control over time and class.

    Forward signature is identical to LatentUNet: model(x, t, c).

    Galaxy10 config:
      LatentUNetCA(latent_channels=4, base_channels=128, channel_mult=(1, 2, 4),
                   num_res_blocks=2, time_emb_dim=256, class_emb_dim=256,
                   num_classes=10, attn_levels=(1,))
    """

    def __init__(
        self,
        latent_channels=4,
        base_channels=128,
        channel_mult=(1, 2),
        num_res_blocks=1,
        time_emb_dim=256,
        class_emb_dim=256,
        num_classes=10,
        attn_levels=(0,),
        cross_attn_heads=4,
    ):
        super().__init__()
        self.null_token     = num_classes
        self.num_res_blocks = num_res_blocks
        channels            = [base_channels * m for m in channel_mult]

        self.time_emb  = SinusoidalEmbedding(time_emb_dim)
        self.class_emb = nn.Embedding(num_classes + 1, class_emb_dim)
        self.in_conv   = nn.Conv2d(latent_channels, channels[0], 3, padding=1)

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_cross  = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        in_ch = channels[0]
        for i, out_ch in enumerate(channels[:-1]):
            blocks = []
            for j in range(num_res_blocks):
                blocks.append(ResBlock(in_ch if j == 0 else out_ch, out_ch, time_emb_dim))
            blocks.append(AttentionBlock(out_ch) if i in attn_levels else nn.Identity())
            self.down_blocks.append(nn.ModuleList(blocks))
            self.down_cross.append(CrossAttentionBlock(out_ch, class_emb_dim, cross_attn_heads))
            self.downsamples.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))
            in_ch = out_ch

        # Bottleneck
        bot_ch = channels[-1]
        self.mid_res1  = ResBlock(in_ch, bot_ch, time_emb_dim)
        self.mid_cross = CrossAttentionBlock(bot_ch, class_emb_dim, cross_attn_heads)
        self.mid_attn  = AttentionBlock(bot_ch)
        self.mid_res2  = ResBlock(bot_ch, bot_ch, time_emb_dim)

        # Decoder
        self.upsamples = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        self.up_cross  = nn.ModuleList()
        in_ch = bot_ch
        for i, skip_ch in reversed(list(enumerate(channels[:-1]))):
            self.upsamples.append(nn.ConvTranspose2d(in_ch, in_ch, 4, stride=2, padding=1))
            blocks = []
            for j in range(num_res_blocks):
                in_c = (in_ch + skip_ch) if j == 0 else skip_ch
                blocks.append(ResBlock(in_c, skip_ch, time_emb_dim))
            blocks.append(AttentionBlock(skip_ch) if i in attn_levels else nn.Identity())
            self.up_blocks.append(nn.ModuleList(blocks))
            self.up_cross.append(CrossAttentionBlock(skip_ch, class_emb_dim, cross_attn_heads))
            in_ch = skip_ch

        self.out = nn.Sequential(
            nn.GroupNorm(8, in_ch), nn.SiLU(),
            nn.Conv2d(in_ch, latent_channels, 1),
        )

    def forward(self, x, t, c):
        time_emb  = self.time_emb(t)                # (B, time_emb_dim)
        class_ctx = self.class_emb(c).unsqueeze(1)  # (B, 1, class_emb_dim)
        h = self.in_conv(x)

        skips = []
        for blocks, cross, down in zip(self.down_blocks, self.down_cross, self.downsamples):
            *res_blocks, attn = blocks
            for res in res_blocks:
                h = res(h, time_emb)
            h = attn(h)
            h = cross(h, class_ctx)
            skips.append(h)
            h = down(h)

        h = self.mid_res1(h, time_emb)
        h = self.mid_cross(h, class_ctx)
        h = self.mid_attn(h)
        h = self.mid_res2(h, time_emb)

        for blocks, up, cross, skip in zip(self.up_blocks, self.upsamples, self.up_cross,
                                           reversed(skips)):
            h = up(h)
            h = torch.cat([h, skip], dim=1)
            *res_blocks, attn = blocks
            for res in res_blocks:
                h = res(h, time_emb)
            h = attn(h)
            h = cross(h, class_ctx)

        return self.out(h)
