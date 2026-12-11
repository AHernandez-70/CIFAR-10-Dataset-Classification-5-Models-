"""Small Vision Transformer (ViT) for 32x32 images."""
import torch
import torch.nn as nn


class ViT(nn.Module):
    def __init__(self, image_size=32, patch_size=4, num_classes=10,
                 dim=128, depth=4, heads=4, mlp_dim=256, dropout=0.1):
        super().__init__()
        num_patches = (image_size // patch_size) ** 2  # 32/4 = 8 -> 8x8 = 64 patches

        # patch embedding: a conv with stride = kernel = patch_size cuts the image into
        # non-overlapping patches and linearly projects each one to a `dim`-sized vector
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

        # learnable [CLS] token: its final state summarises the whole image for classification
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))

        # learnable positional embeddings: attention has no notion of order/location otherwise
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.embed_dropout = nn.Dropout(dropout)

        # transformer encoder: `depth` blocks of (self-attention + MLP), each with
        # residual connections; pre-norm (norm_first) trains more stably
        block = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=mlp_dim, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=depth, enable_nested_tensor=False)

        # classification head on the [CLS] token
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)                
        x = x.flatten(2).transpose(1, 2)        
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)         
        x = self.embed_dropout(x + self.pos_embed)
        x = self.encoder(x)                    
        return self.head(self.norm(x[:, 0]))    