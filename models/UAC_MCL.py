import torch
import torch.nn as nn
import torchvision.models as models
import torchvision
from collections import OrderedDict
from einops import rearrange
from einops.layers.torch import Rearrange
import torch.nn.functional as F
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=kernel_size,
                              stride=stride,
                              padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class UP(nn.Module):
    def __init__(self):
        super(UP, self).__init__()

        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear')

    def forward(self, x):
        x = self.upsample(x)
        return x







class encoder(nn.Module):
    def __init__(self, num_classes):
        super(encoder, self).__init__()

        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        # Encoder
        self.encoder1_conv = resnet.conv1
        self.encoder1_bn = resnet.bn1
        self.encoder1_relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.encoder2 = resnet.layer1
        self.encoder3 = resnet.layer2
        self.encoder4 = resnet.layer3
        self.encoder5 = resnet.layer4

    def forward(self, x):
        e1 = self.encoder1_conv(x)
        e1 = self.encoder1_bn(e1)
        e1 = self.encoder1_relu(e1)
        e1_pool = self.maxpool(e1)

        e2 = self.encoder2(e1_pool)

        e3 = self.encoder3(e2)

        e4 = self.encoder4(e3)

        e5 = self.encoder5(e4)


        return e1, e2, e3, e4, e5


class DynamicAttention(nn.Module):
    def __init__(self,
                 dim_in,
                 dim_out,
                 num_heads,
                 qkv_bias=False,
                 attn_drop=0.,
                 proj_drop=0.,
                 method='dw_bn',
                 kernel_size=3,
                 stride_kv=1,
                 stride_q=1,
                 padding_kv=1,
                 padding_q=1,
                 with_cls_token=False,
                 **kwargs
                 ):
        super().__init__()
        self.stride_kv = stride_kv
        self.stride_q = stride_q
        self.dim = dim_out
        self.num_heads = num_heads
        self.scale = dim_out ** -0.5
        self.with_cls_token = with_cls_token

        self.conv_proj_q = self._build_projection(
            dim_in, dim_out, kernel_size, padding_q,
            stride_q, 'linear' if method == 'avg' else method
        )
        self.conv_proj_k = self._build_projection(
            dim_in, dim_out, kernel_size, padding_kv,
            stride_kv, method
        )
        self.conv_proj_v = self._build_projection(
            dim_in, dim_out, kernel_size, padding_kv,
            stride_kv, method
        )

        self.proj_q = nn.Linear(dim_out, dim_out, bias=qkv_bias)
        self.proj_k = nn.Linear(dim_out, dim_out, bias=qkv_bias)
        self.proj_v = nn.Linear(dim_out, dim_out, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim_out, dim_out)
        self.proj_drop = nn.Dropout(proj_drop)
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def _build_projection(self,
                          dim_in,
                          dim_out,
                          kernel_size,
                          padding,
                          stride,
                          method):
        if method == 'dw_bn':
            proj = nn.Sequential(OrderedDict([
                ('conv', nn.Conv2d(
                    dim_in,
                    dim_out,
                    kernel_size=kernel_size,
                    padding=padding,
                    stride=stride,
                    bias=False,
                    groups=dim_out
                )),
                ('bn', nn.BatchNorm2d(dim_out)),
                ('rearrage', Rearrange('b c h w -> b (h w) c')),
            ]))
        elif method == 'avg':
            proj = nn.Sequential(OrderedDict([
                ('avg', nn.AvgPool2d(
                    kernel_size=kernel_size,
                    padding=padding,
                    stride=stride,
                    ceil_mode=True
                )),
                ('rearrage', Rearrange('b c h w -> b (h w) c')),
            ]))
        elif method == 'linear':
            proj = None
        else:
            raise ValueError('Unknown method ({})'.format(method))

        return proj

    def cue_sample(self, x, h, w, cue=None, scale=2):
        # feature: b c h w
        # cue: b 1 h w
        if scale == 1:
            return x
        # elif cue == None:
        #     x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
        #     x = F.avg_pool2d(x, kernel_size=(3, 3), stride=scale, padding=(1, 1))
        #     x = rearrange(x, 'b c h w -> b (h w) c')
        else:
            x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
            b, c, h, w = x.shape
            quantile = torch.quantile(cue.flatten(1), 1 - 1 / (scale * scale), dim=1)  # quantile value
            quantile = rearrange(quantile, '(b x y z) -> b x y z', x=1, y=1, z=1)  # b 1 1 1
            indexes = (cue > quantile)  # b 1 H W (bool)
            indexes = indexes.repeat(1, c, 1, 1)  # index b c H W
            if torch.sum(indexes) == b * c * (h // scale) * (w // scale):
                x = x[indexes].view(b, c, h // scale, w // scale)  # b c H W to b c h w h=H/2 w=W/2
                x = rearrange(x, 'b c h w -> b (h w) c')
            else:
                x = nn.AdaptiveAvgPool2d((h // scale, w // scale))(x)
                x = rearrange(x, 'b c h w -> b (h w) c')
        return x

    def forward_conv(self, x, h, w, cue=None, scale=1):


        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
        b, c, h, w = x.shape

        if self.conv_proj_q is not None:
            q = self.conv_proj_q(x)
        else:
            q = rearrange(x, 'b c h w -> b (h w) c')

        if self.conv_proj_k is not None:
            k = self.conv_proj_k(x)
            k = self.cue_sample(k, h, w, cue=cue, scale=scale)
        else:
            k = rearrange(x, 'b c h w -> b (h w) c')
            k = self.cue_sample(k, cue=cue, scale=scale)

        if self.conv_proj_v is not None:
            v = self.conv_proj_v(x)
            v = self.cue_sample(v, h, w, cue=cue, scale=scale)
        else:
            v = rearrange(x, 'b c h w -> b (h w) c')
            v = self.cue_sample(v, h, w, cue=cue, scale=scale)



        return q, k, v

    def forward(self, x, h, w, cue=None, scale=1, r=None):
        if (
                self.conv_proj_q is not None
                or self.conv_proj_k is not None
                or self.conv_proj_v is not None
        ):
            q, k, v = self.forward_conv(x, h, w, cue, scale)

        q = rearrange(self.proj_q(q), 'b t (h d) -> b h t d', h=self.num_heads)
        k = rearrange(self.proj_k(k), 'b t (h d) -> b h t d', h=self.num_heads)
        v = rearrange(self.proj_v(v), 'b t (h d) -> b h t d', h=self.num_heads)

        attn_score = torch.einsum('bhlk,bhtk->bhlt', [q, k]) * self.scale
        attn = F.softmax(attn_score, dim=-1)
        attn = self.attn_drop(attn)
        x = torch.einsum('bhlt,bhtv->bhlv', [attn, v])
        x = rearrange(x, 'b h t d -> b t (h d)')

        x = self.proj(x)
        x = self.proj_drop(x)

        return x




class BasicConv2d(nn.Module):

    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True,
                 bn=True, bias=False):
        super(BasicConv2d, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU(inplace=True) if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class DeformConv(nn.Module):

    def __init__(self, in_channels, out_channels, padding=0, groups=1, kernel_size=(3, 3),stride=1, dilation=1, relu=True,
                 bn=True,bias=True):
        super(DeformConv, self).__init__()

        self.offset_net = nn.Conv2d(in_channels=in_channels,
                                    out_channels=2 * kernel_size[0] * kernel_size[1],
                                    kernel_size=kernel_size,
                                    padding=padding,
                                    stride=stride,
                                    dilation=dilation,
                                    bias=True)

        self.deform_conv = torchvision.ops.DeformConv2d(in_channels=in_channels,
                                                        out_channels=out_channels,
                                                        kernel_size=kernel_size,
                                                        padding=padding,
                                                        groups=groups,
                                                        stride=stride,
                                                        dilation=dilation,
                                                        bias=False)

    def forward(self, x):
        offsets = self.offset_net(x)
        out = self.deform_conv(x, offsets)
        return out



class MDAA(nn.Module):
    def __init__(self, in_channel,out_channel,d2,d3,num_heads = 4):
        super(MDAA, self).__init__()
        self.branch0 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 3, padding=1))
        self.branch1 = nn.Sequential(
            BasicConv2d(out_channel, out_channel, 3, padding=1, dilation=1))
        self.branch2 = nn.Sequential(
            BasicConv2d(out_channel, out_channel, 3, padding=d2, dilation=d2))
        self.branch3 = nn.Sequential(
            BasicConv2d(out_channel, out_channel, 3, padding=d3, dilation=d3))
        self.branch4 = nn.Sequential(
            DeformConv(out_channel, out_channel, kernel_size=(3, 3), padding=1)
        )
        self.conv1 = nn.Sequential(
            BasicConv2d(4 * out_channel, out_channel, 3, padding=1))
        self.conv2 = nn.Sequential(
            BasicConv2d(out_channel, out_channel, 3, padding=1))


        self.norm1 = nn.LayerNorm(out_channel)
        self.attn = DynamicAttention(
        out_channel,out_channel, num_heads, False)
    def forward(self, x,cue=None,scale =1):
        x0 = self.branch0(x)
        x1 = self.branch1(x0)  # d=1
        x2 = self.branch2(x0)  # d=d2
        x3 = self.branch3(x0)  # d=d3
        x4 = self.branch4(x0)

        x_cat = torch.cat([x1, x2, x3,x4], dim=1)

        x_cat_final = self.conv1(x_cat)
        h = x_cat_final.shape[2]
        w = x_cat_final.shape[3]
        x_cat_final0 = rearrange(x_cat_final, 'b c h w -> b (h w) c')

        x_cat_final1 = self.norm1(x_cat_final0)
        x_cat_final_attn = self.attn(x_cat_final1, h, w, cue, scale, None)
        x_cat_final_attn = rearrange(x_cat_final_attn, 'b (h w) c -> b c h w', h=h, w=w)
        out = x0 + x_cat_final_attn
        out = self.conv2(out)



        return out





class EmbeddingHead(nn.Module):
    def __init__(self, dim_in, embed_dim, embed='convmlp'):
        super(EmbeddingHead, self).__init__()

        if embed == 'linear':
            self.embed = nn.Conv2d(dim_in, embed_dim, kernel_size=1)
        elif embed == 'convmlp':
            self.embed = nn.Sequential(
                nn.Conv2d(dim_in, dim_in, kernel_size=1),
                nn.BatchNorm2d(dim_in),
                nn.ReLU(),
                nn.Conv2d(dim_in, embed_dim, kernel_size=1)
            )

    def forward(self, x):
        return F.normalize(self.embed(x), p=2, dim=1)

class UAC_MCL(nn.Module):
    def __init__(self, num_classes, dropout=0.1):
        super(UAC_MCL, self).__init__()

        self.encoder1 = encoder(2)



        self.MDAA1 = MDAA(64 + 64, 64,d2 =3,d3 =5,num_heads=1)
        self.MDAA2 = MDAA(128 + 256, 64,d2 =3,d3 =5,num_heads=1)
        self.MDAA3 = MDAA(256 + 512, 128,d2 =2,d3 =3,num_heads=2)
        self.MDAA4 = MDAA(512 + 1024, 256,d2 =2,d3 =3,num_heads=4)
        self.MDAA5 = MDAA(2048, 512,d2 =2,d3 =3,num_heads=8)

        self.embed_head = EmbeddingHead(dim_in=2048, embed_dim=256, embed='convmlp')

        self.decoder5 = UP()
        self.decoder4 = UP()
        self.decoder3 = UP()
        self.decoder2 = UP()
        self.decoder1 = UP()


        self.outconv5 = nn.Sequential(
            ConvBlock(512, 256, kernel_size=3, stride=1, padding=1),
            nn.Dropout2d(dropout),
            nn.Conv2d(256, num_classes, 1)
        )

        self.outconv4 = nn.Sequential(
            ConvBlock(256, 128, kernel_size=3, stride=1, padding=1),
            nn.Dropout2d(dropout),
            nn.Conv2d(128, num_classes, 1)
        )
        self.outconv3 = nn.Sequential(
            ConvBlock(128, 56, kernel_size=3, stride=1, padding=1),
            nn.Dropout2d(dropout),
            nn.Conv2d(56, num_classes, 1)
        )
        self.outconv2 = nn.Sequential(
            ConvBlock(64, 32, kernel_size=3, stride=1, padding=1),
            nn.Dropout2d(dropout),
            nn.Conv2d(32, num_classes, 1)
        )


        self.outconv = nn.Sequential(
            ConvBlock(64, 32, kernel_size=3, stride=1, padding=1),
            nn.Dropout2d(dropout),
            nn.Conv2d(32, num_classes, 1)
        )




    def forward(self, x):
        e1, e2, e3, e4, e5 = self.encoder1(x)
        embedding = self.embed_head(e5)
        d5 = self.decoder5(self.MDAA5(e5))
        out5 = self.outconv5(d5)
        out5 =F.softmax(out5, dim=1)

        d5_e4 = self.MDAA4(torch.cat((d5, e4), dim=1),out5[:, 1, :, :].unsqueeze(1),scale = 2)
        d4 = self.decoder4(d5_e4)
        out4 = self.outconv4(d4)
        out4 = F.softmax(out4, dim=1)
        d4_e3 = self.MDAA3(torch.cat((d4, e3), dim=1),out4[:, 1, :, :].unsqueeze(1),scale=4)
        d3 = self.decoder3(d4_e3)
        out3 = self.outconv3(d3)
        out3 = F.softmax(out3, dim=1)
        d3_e2 = self.MDAA2(torch.cat((d3, e2), dim=1),out3[:, 1, :, :].unsqueeze(1),scale=8)
        d2 = self.decoder2(d3_e2)
        out2 = self.outconv2(d2)
        out2 = F.softmax(out2, dim=1)
        d1 = self.decoder1(self.MDAA1(torch.cat((d2, e1), dim=1),out2[:, 1, :, :].unsqueeze(1),scale=16))
        out1 = self.outconv(d1)
        out1 = F.softmax(out1, dim=1)

        return out1,embedding,out2,out3,out4,out5