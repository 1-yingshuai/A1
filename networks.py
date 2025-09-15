import self as self
import torch
import torch.nn as nn
import torch.nn.functional as F
import functools

from pandas._libs import reduction
from torch.autograd import Variable
from timm.models.layers import trunc_normal_
from einops import repeat
import numpy as np
import typing as t
from typing import List, Dict


###############################################################################
# Functions初始化权重
###############################################################################
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find('BatchNorm2d') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)#偏置初始化

#构建规范化层函数
def get_norm_layer(norm_type='instance'):
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True)#有可学习的仿射变换
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False)
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)#异常
    return norm_layer

#创建和初始化生成器
def define_G(input_nc, output_nc, ngf, netG, n_downsample_global=3, n_blocks_global=9, n_local_enhancers=1,
             n_blocks_local=3, norm='instance', gpu_ids=()):
    norm_layer = get_norm_layer(norm_type=norm)
    if netG == 'global':
        netG = GlobalGenerator(input_nc, output_nc, ngf, n_downsample_global, n_blocks_global, norm_layer())
    elif netG == 'local':
        netG = LocalEnhancer(input_nc, output_nc, ngf, n_downsample_global, n_blocks_global,
                             n_local_enhancers, n_blocks_local, norm_layer())
    elif netG == 'encoder':
        netG = Encoder(input_nc, output_nc, ngf, n_downsample_global, norm_layer())
    else:
        raise ('generator not implemented!')#异常
    print(netG)
    if len(gpu_ids) > 0:#有可用的GPU
        assert (torch.cuda.is_available())
        netG.cuda(gpu_ids(0))
    netG.apply(weights_init)#对生成器模型中的所有卷积层和全连接层应用权重初始化函数 weights_init
    return netG

#创建和初始化判别器
def define_D(input_nc, ndf, n_layers_D, norm='instance', use_sigmoid=False, num_D=1, getIntermFeat=False, gpu_ids=()):
    norm_layer = get_norm_layer(norm_type=norm)
    netD = MultiscaleDiscriminator(input_nc, ndf, n_layers_D, norm_layer(), use_sigmoid, num_D, getIntermFeat)
    print(netD)
    if len(gpu_ids) > 0:
        assert (torch.cuda.is_available())
        netD.cuda(gpu_ids(0))
    netD.apply(weights_init)
    return netD

#创建和初始化残差网络
def define_R(gpu_ids=()):
    netR = ResidualImage()
    print(netR)
    if len(gpu_ids) > 0:
        assert (torch.cuda.is_available())
        netR.cuda(gpu_ids(0))
    netR.apply(weights_init)
    return netR


def print_network(net):
    if isinstance(net, list):#确保模型是否在列表中
        net = net[0]
    num_params = 0#存储参数
    for param in net.parameters():
        num_params += param.numel()#对于每个参数，使用 param.numel() 获取参数中的元素数量（即参数的形状乘积），并将其累加到 num_params 中
    print(net)
    print('Total number of parameters: %d' % num_params)


##############################################################################
# Losses
##############################################################################
class GANLoss(nn.Module):
    def __init__(self, use_lsgan=True, target_real_label=1.0, target_fake_label=0.0,
                 tensor=torch.FloatTensor):
        super(GANLoss, self).__init__()
        self.real_label = target_real_label
        self.fake_label = target_fake_label
        self.real_label_var = None#初始化用于存储真实标签的variable的实例变量
        self.fake_label_var = None
        self.Tensor = tensor
        if use_lsgan:
            self.loss = nn.MSELoss()
        else:
            self.loss = nn.BCELoss()

    def get_target_tensor(self, input, target_is_real):#创建真实或虚假标签的Variable
        target_tensor = None
        if target_is_real:
            create_label = ((self.real_label_var is None) or
                            (self.real_label_var.numel() != input.numel()))
            if create_label:
                real_tensor = self.Tensor(input.size()).fill_(self.real_label)#创建一个与输入相同大小的Tensor，并用真实标签的值填充它
                self.real_label_var = Variable(real_tensor, requires_grad=False)#将Tensor转换为Variable，并设置为不需要计算梯度
            target_tensor = self.real_label_var
        else:
            create_label = ((self.fake_label_var is None) or
                            (self.fake_label_var.numel() != input.numel()))
            if create_label:
                fake_tensor = self.Tensor(input.size()).fill_(self.fake_label)
                self.fake_label_var = Variable(fake_tensor, requires_grad=False)
            target_tensor = self.fake_label_var
        return target_tensor

    def __call__(self, input, target_is_real):#input 代表模型的预测输出，而 target_is_real 是一个布尔值，表示输入是否为真实图像的预测
        if isinstance(input[0], list):
            loss = 0
            for input_i in input:
                pred = input_i[-1]#模型的最后一个输出
                target_tensor = self.get_target_tensor(pred, target_is_real)#会根据 target_is_real 的值来确定是真实标签还是虚假标签
                loss += self.loss(pred, target_tensor)
            return loss
        else:#只包含一个模型的预测
            target_tensor = self.get_target_tensor(input[-1], target_is_real)
            return self.loss(input[-1], target_tensor)

#感知损失
class VGGLoss(nn.Module):
    def __init__(self, gpu_ids):
        super(VGGLoss, self).__init__()#调用父类初始化函数
        self.vgg = Vgg19().cuda()#将预训练的VGG移动到GPU上
        self.criterion = nn.L1Loss()#L1损失函数，用于计算两个张量之间的绝对差异
        self.weights = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]

    def forward(self, x, y):#前向传播函数
        x_vgg, y_vgg = self.vgg(x), self.vgg(y)#输入图像和目标图像，获取不同层的特征映射
        loss = 0
        for i in range(len(x_vgg)):#遍历特征映射的每一层
            loss += self.weights[i] * self.criterion(x_vgg[i], y_vgg[i].detach())#对每一层的特征映射差异计算L1损失，并乘以相应的权重，然后累加
        return loss

##############################################################################
# Generator
##############################################################################
class LocalEnhancer(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=32, n_downsample_global=3, n_blocks_global=9,
                 n_local_enhancers=1, n_blocks_local=3, norm_layer=nn.BatchNorm2d, padding_type='reflect',):
        super(LocalEnhancer, self).__init__()
        self.n_local_enhancers = n_local_enhancers#控制网络中的增强器的数量

        ###### global generator model将全局生成器的高层特征与局部增强器结合起来，以实现更好的图像增强效果 #####
        ngf_global = ngf * (2 ** n_local_enhancers)
        model_global = GlobalGenerator(input_nc, output_nc, ngf_global, n_downsample_global, n_blocks_global,
                                       norm_layer).model
        model_global = [model_global[i] for i in
                        range(len(model_global) - 3)]  # 全局生成器的模型中移除最后的三个层，保留高层特征，而不是直接传给局部增强器
        self.model = nn.Sequential(*model_global)#将处理后的全局生成器模型组织成一个顺序模块

        ###### local enhancer layers####
        for n in range(1, n_local_enhancers + 1):
            ### downsample(两个卷积层、两个规范化层和两个relu激活函数)
            ngf_global = ngf * (2 ** (n_local_enhancers - n))
            model_downsample = [nn.ReflectionPad2d(3), nn.Conv2d(input_nc, ngf_global, kernel_size=7, padding=0),
                                norm_layer(ngf_global), nn.ReLU(True),
                                nn.Conv2d(ngf_global, ngf_global * 2, kernel_size=3, stride=2, padding=1),
                                norm_layer(ngf_global * 2), nn.ReLU(True)]
            ### residual blocks
            model_upsample = []#存储上采样模型
            for i in range(n_blocks_local):#n_blocks_local局部增强器中的残差快的数量
                model_upsample += [ResnetBlock(ngf_global * 2, padding_type=padding_type, norm_layer=norm_layer)]

            ### upsample（包括一个卷积转置层、一个规范化层和一个relu激活函数）
            model_upsample += [
                nn.ConvTranspose2d(ngf_global * 2, ngf_global, kernel_size=3, stride=2, padding=1, output_padding=1),
                norm_layer(ngf_global), nn.ReLU(True)]

            ### final convolution-将特征映射转换为 output_nc 通道，并应用Tanh函数以获得最终的图像输出
            if n == n_local_enhancers:
                model_upsample += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
                                   nn.Tanh()]

            setattr(self, 'model' + str(n) + '_1', nn.Sequential(*model_downsample))
            setattr(self, 'model' + str(n) + '_2', nn.Sequential(*model_upsample))
        #创建一个平均池化层 self.downsample，用于在下采样过程中减小特征图的大小
        self.downsample = nn.AvgPool2d(3, stride=2, padding=(1, 1), count_include_pad=False)

    #局部增强器的前向传播过程
    def forward(self, input):
        ### create input pyramid
        input_downsampled = [input]#存储下采样后的图像
        for i in range(self.n_local_enhancers):#局部增强器的数量
            input_downsampled.append(self.downsample(input_downsampled[-1]))#对列表中的最后一个元素进行下采样，并将结果添加到列表中

        ### output at coarest level
        output_prev = self.model(input_downsampled[-1])#使用 self.model 方法对列表中的最后一个元素进行处理
        ### build up one layer at a time
        for n_local_enhancers in range(1, self.n_local_enhancers + 1):
            model_downsample = getattr(self, 'model' + str(n_local_enhancers) + '_1')#获取当前局部增强器的下采样模型
            model_upsample = getattr(self, 'model' + str(n_local_enhancers) + '_2')#获取当前局部增强器的上采样模型
            input_i = input_downsampled[self.n_local_enhancers - n_local_enhancers]#获取当前局部增强器的图像
            output_prev = model_upsample(model_downsample(input_i) + output_prev)
        return output_prev

class GlobalGenerator(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=64, n_downsample_global=3, n_blocks_global=9, norm_layer=nn.BatchNorm2d,
                 padding_type='reflect', in_channels=64, inp_dim=None, out_dim=None,hw_shape = (56,56)):
        assert (n_blocks_global >= 0)
        super(GlobalGenerator, self).__init__()
        activation = nn.ReLU(True)

        first = [nn.ReflectionPad2d(3), nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0), norm_layer(ngf), activation]
        downs = []#存储下采样层
        feat_ext1 = []
        feat_ext2 = []

        res1 = []#存储第一个残差快
        res2 = []
        res3 = []
        res4 = []

        ups = []#存储上采样层

        ### downsample

        for i in range(n_downsample_global):
            mult = 2 ** i
            downs += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1),
                      norm_layer(ngf * mult * 2), activation]
#new1
        self.feat_ext1 = nn.Sequential(*[Dual_Branch_Attention(in_channels, 2, reduction) for _ in range(2)])
        self.feat_ext2 = nn.Sequential(*[Dual_Branch_Attention (in_channels, 2, reduction) for _ in range(2)])

        ### ResnetBlock_with_TCA（增强上下文感知能力）
        mult = 2 ** n_downsample_global#每次下采样，特征数乘以2
        self.n_blocks = n_blocks_global#控制网络残差快的数量

        for i in range(n_blocks_global // 5):
            res1 += [AOT_with_TCA(dilate=2)]
        for i in range(n_blocks_global // 5):
            res2 += [AOT_with_TCA(dilate=3)]
        for i in range(n_blocks_global // 5):
            res3 += [AOT_with_TCA(dilate=4)]
        for i in range(n_blocks_global // 5):
            res4 += [AOT_with_TCA(dilate=1)]

        self.conv_change = nn.Conv2d(256, 64, kernel_size=1)  # 将256通道转换为64通道
        self.assa = WindowAttention_sparse(dim=256 * 4, num_heads=8, hw_shape=hw_shape)
#new3
        self.gate = nn.Sequential (nn.Conv2d (ngf*4*4, 4, kernel_size= 3, padding= 1),nn.Sigmoid ())

        #self.gate = nn.ConvTranspose2d(256 * 4, 4, 3, 1, 1, bias=True)#256个输入通道，4个输出通道,生成权重
        #self.gate = nn.Conv2d(256 * 4, 4, 3, 1, 1, bias=True)
        ### upsample
        for i in range(n_downsample_global):
            mult = 2 ** (n_downsample_global - i)
            ups += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2), kernel_size=3, stride=2, padding=1,
                                       output_padding=1),
                    norm_layer(int(ngf * mult / 2)), activation]
        Last = [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0), nn.Tanh()]

        self.first = nn.Sequential(*first)
        self.downs = nn.Sequential(*downs)
        self.feat_ext1 = nn.Sequential(*feat_ext1)
        self.task_adaptor = Task_Adaptor()#创建一个Task_Adaptor实例

        self.res1 = nn.Sequential(*res1)
        self.res2 = nn.Sequential(*res2)
        self.res3 = nn.Sequential(*res3)
        self.res4 = nn.Sequential(*res4)


        self.ups = nn.Sequential(*ups)
        self.feat_ext2 = nn.Sequential(*feat_ext2)
        self.Last = nn.Sequential(*Last)
    #前向传播过程
    def forward(self, input):
        output = self.first(input)
        output = self.downs(output)
        output = self.feat_ext1(output)
        task_output = self.task_adaptor(output)

        O1 = output.clone()

        for idx in range(self.n_blocks // 5):
            output = self.res1[idx]([output, task_output])

        output = output + O1#保证特征图的大小不变
        O2 = output.clone()

        for idx in range(self.n_blocks // 5):
            output = self.res2[idx]([output, task_output])

        output = output + O2
        O3 = output.clone()

        for idx in range(self.n_blocks // 5):
            output = self.res3[idx]([output, task_output])
        output = output + O3

        for idx in range(self.n_blocks // 5):
            output = self.res4[idx]([output, task_output])

        # gated fusion
        fused_feature = torch.cat((O1, O2, O3, output), dim=1)
        B, C, H, W = fused_feature.shape
        fused_feature = fused_feature.view(B, C, H * W).permute(0, 2, 1)
        fused_feature = self.assa (fused_feature )
        fused_feature = fused_feature.permute(0, 2, 1).view(B, C, H, W)

        gates = self.gate (fused_feature )
        output = O1 * gates[:, [0], :, :] + O2 * gates[:, [1], :, :] + O3 * gates[:, [2], :, :] + output * gates[:, [3], :, :]

        output = self.ups(output)  # 上采样
        output = self.feat_ext2(output)
        output = self.Last(output)
        return output, task_output

def conv_bn(inp, oup, stride, conv_layer=nn.Conv2d, norm_layer=nn.BatchNorm2d, nlin_layer=nn.ReLU):
    return nn.Sequential(
        conv_layer(inp, oup, 3, stride, 1, bias=False),
        norm_layer(oup),
        nlin_layer(inplace=True)
    )


def conv_1x1_bn(inp, oup, conv_layer=nn.Conv2d, norm_layer=nn.BatchNorm2d, nlin_layer=nn.ReLU):
    return nn.Sequential(
        conv_layer(inp, oup, 1, 1, 0, bias=False),
        # norm_layer(oup),
        nlin_layer(inplace=True)
    )

class Dual_Branch_Attention(nn.Module):
    def __init__(self, num_features, num_rcab, reduction):
        super(Dual_Branch_Attention, self).__init__()
        layers = []
        for _ in range(num_rcab):
            layers.append(DB_Attention(num_features, reduction))
        layers.append(nn.Conv2d(num_features, num_features, kernel_size=3, padding=1, bias=False))
        self.module = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.module(x)

class DB_Attention(nn.Module):
    def __init__(self, n_feat, reduction=8, bias=False, act=nn.LeakyReLU(negative_slope=0.2,inplace=True), groups =1):
        super(DB_Attention , self).__init__()
        self.n_feat = n_feat
        self.groups = groups
        self.reduction = reduction

        # modules_body = [nn.Conv2d(n_feat, n_feat, 3,1,1 , bias=bias, groups=groups), act, nn.Conv2d(n_feat, n_feat, 3,1,1 , bias=bias, groups=groups)]
        modules_body = [SmoothDilatedResidualBlock(n_feat, dilation=2), act,
                        SmoothDilatedResidualBlock(n_feat, dilation=3), act,
                        SmoothDilatedResidualBlock(n_feat, dilation=4)]
        self.body = nn.Sequential(*modules_body)

        self.gcnet = nn.Sequential(GCA(n_feat, n_feat))#全局注意力
        self.conv1x1 = SmoothDilatedResidualBlock(n_feat, dilation=1)
        self.scsa = SAMS (n_feat, head_num=4)  #通道注意力

    def forward(self, x):
        res = self.body(x)
        res_gca = self.gcnet(res)
        res_scsa = self.scsa(res)
        res = res_gca + res_scsa
        res = self.conv1x1(res)
        res += x
        return res

class GCA(nn.Module):
    def __init__(self, inplanes, planes, act=nn.LeakyReLU(negative_slope=0.2,inplace=True), bias=False):
        super(GCA, self).__init__()
        self.conv_mask = nn.Conv2d(inplanes, 1, kernel_size=1, bias=bias)
        self.softmax = nn.Softmax(dim=2)
        self.channel_add_conv = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=1, bias=bias),
            act,
            nn.Conv2d(planes, inplanes, kernel_size=1, bias=bias)
        )

    def spatial_pool(self, x):
        batch, channel, height, width = x.size()
        input_x = x
        input_x = input_x.view(batch, channel, height * width)
        input_x = input_x.unsqueeze(1)
        context_mask = self.conv_mask(x)
        context_mask = context_mask.view(batch, 1, height * width)
        context_mask = self.softmax(context_mask)
        context_mask = context_mask.unsqueeze(3)
        context = torch.matmul(input_x, context_mask)
        context = context.view(batch, channel, 1, 1)
        return context

    def forward(self, x):
        context = self.spatial_pool(x)
        channel_add_term = self.channel_add_conv(context)
        x = x + channel_add_term
        return x

class SEConv(nn.Module):
    def __init__(self, kernel_size):
        super(SEConv, self).__init__()
        assert kernel_size % 2 == 1, 'kernel size should be odd'
        self.padding = (kernel_size - 1) // 2
        weight_tensor = torch.zeros(1, 1, kernel_size, kernel_size)
        weight_tensor[0, 0, (kernel_size - 1) // 2, (kernel_size - 1) // 2] = 1
        self.weight = nn.Parameter(weight_tensor)
        self.kernel_size = kernel_size

    def forward(self, x):
        inc = x.size(1)
        expand_weight = self.weight.expand(inc, 1, self.kernel_size, self.kernel_size).contiguous()
        return F.conv2d(x, expand_weight, None, 1, self.padding, 1, inc)

class SmoothDilatedResidualBlock(nn.Module):
    def __init__(self, channel_num, dilation=1, group=1):
        super(SmoothDilatedResidualBlock, self).__init__()
        self.pre_conv1 = SEConv(dilation * 2 - 1)
        self.conv1 = nn.Conv2d(channel_num, channel_num, 3, 1, padding=dilation, dilation=dilation, groups=group, bias=False)
        self.norm1 = nn.InstanceNorm2d(channel_num, affine=True)
        self.pre_conv2 = SEConv(dilation * 2 - 1)
        self.conv2 = nn.Conv2d(channel_num, channel_num, 3, 1, padding=dilation, dilation=dilation, groups=group, bias=False)
        self.norm2 = nn.InstanceNorm2d(channel_num, affine=True)

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(self.pre_conv1(x))))
        y = self.norm2(self.conv2(self.pre_conv2(y)))
        return F.relu(x + y)

class SAMS(nn.Module):
    def __init__(self, dim: int, head_num: int, window_size: int = 7, group_kernel_sizes: List[int] = (3, 5, 7, 9), qkv_bias: bool = False, fuse_bn: bool = False, norm_cfg: Dict = dict(type='BN'), act_cfg: t.Dict = dict(type='ReLU'), down_sample_mode: str = 'avg_pool', attn_drop_ratio: float = 0., gate_layer: str = 'sigmoid'):
        super(SAMS , self).__init__()
        self.dim = dim
        self.head_num = head_num
        self.head_dim = dim // head_num
        self.scaler = self.head_dim ** -0.5
        self.window_size = window_size
        self.qkv_bias = qkv_bias
        self.fuse_bn = fuse_bn
        self.down_sample_mode = down_sample_mode
        self.group_chans = self.dim // 4
        self.local_dwc = nn.Conv1d(self.group_chans, self.group_chans, kernel_size=group_kernel_sizes[0], padding=group_kernel_sizes[0] // 2, groups=self.group_chans)
        self.global_dwc_s = nn.Conv1d(self.group_chans, self.group_chans, kernel_size=group_kernel_sizes[1], padding=group_kernel_sizes[1] // 2, groups=self.group_chans)
        self.global_dwc_m = nn.Conv1d(self.group_chans, self.group_chans, kernel_size=group_kernel_sizes[2], padding=group_kernel_sizes[2] // 2, groups=self.group_chans)
        self.global_dwc_l = nn.Conv1d(self.group_chans, self.group_chans, kernel_size=group_kernel_sizes[3], padding=group_kernel_sizes[3] // 2, groups=self.group_chans)
        self.sa_gate = nn.Softmax(dim=2) if gate_layer == 'softmax' else nn.Sigmoid()
        self.norm_h = nn.GroupNorm(4, dim)
        self.norm_w = nn.GroupNorm(4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h_, w_ = x.size()
        x_h = x.mean(dim=3)
        l_x_h, g_x_h_s, g_x_h_m, g_x_h_l = torch.split(x_h, self.group_chans, dim=1)
        x_w = x.mean(dim=2)
        l_x_w, g_x_w_s, g_x_w_m, g_x_w_l = torch.split(x_w, self.group_chans, dim=1)
        x_h_attn = self.sa_gate(self.norm_h(torch.cat((self.local_dwc(l_x_h), self.global_dwc_s(g_x_h_s), self.global_dwc_m(g_x_h_m), self.global_dwc_l(g_x_h_l)), dim=1)))
        x_h_attn = x_h_attn.view(b, c, h_, 1)
        x_w_attn = self.sa_gate(self.norm_w(torch.cat((self.local_dwc(l_x_w), self.global_dwc_s(g_x_w_s), self.global_dwc_m(g_x_w_m), self.global_dwc_l(g_x_w_l)), dim=1)))
        x_w_attn = x_w_attn.view(b, c, 1, w_)
        x = x * x_h_attn * x_w_attn
        return x

class SEModule(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)#将输入特征图的大小缩减到1x1，以捕获全局上下文信息
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Hardsigmoid(inplace=True)#生成权重图，用于对原始特征图进行加权
            # nn.Sigmoid()
        )

    def forward(self, x):#输入特征图，生成加权特征图
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)#使用 expand_as 方法扩展 y 的形状，使其与 x 相同，以便可以进行逐元素乘法


class MobileBottleneck(nn.Module):#1x1的卷积层用于扩展通道数，深度可分离卷积层用于提取特征，SE模块用于特征重标定，1x1的卷积层用于压缩通道数
    def __init__(self, inp, oup, kernel, stride, exp, se=False, nl='RE'):
        super(MobileBottleneck, self).__init__()
        assert stride in [1, 2]
        assert kernel in [3, 5]
        padding = (kernel - 1) // 2#确保特征图的尺寸不变
        self.use_res_connect = stride == 1 and inp == oup#标志是否使用残差链接

        conv_layer = nn.Conv2d#创建卷积层
        norm_layer = nn.BatchNorm2d#创建批量规范化层
        if nl == 'RE':
            nlin_layer = nn.ReLU  # or ReLU6
        elif nl == 'HS':
            nlin_layer = nn.Hardswish
        else:
            raise NotImplementedError
        if se:
            SELayer = SEModule
        else:
            SELayer = nn.Identity

        self.conv = nn.Sequential(
            # pw-扩展通道数
            conv_layer(inp, exp, 1, 1, 0, bias=False),
            # norm_layer(exp),
            nlin_layer(inplace=True),
            # dw-可分离卷积
            conv_layer(exp, exp, kernel, stride, padding, groups=exp, bias=False),
            # norm_layer(exp),
            SELayer(exp),
            nlin_layer(inplace=True),
            # pw-linear
            conv_layer(exp, oup, 1, 1, 0, bias=False),
            # norm_layer(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


# assa LP(new3)
class LinearProjection(nn.Module):
    def __init__(self, dim=1024, heads=8, dim_head=64, bias=True, num_heads=4):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.to_q = nn.Linear(dim, inner_dim, bias=bias)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=bias)
        self.dim = dim
        self.inner_dim = inner_dim

    def forward(self, x, attn_kv=None):
        B, N, C = x.shape
        if attn_kv is not None:
            attn_kv = attn_kv.unsqueeze(0).repeat(B, 1, 1)
        else:
            attn_kv = x
        N_kv = attn_kv.size(1)
        q = self.to_q(x).reshape(B, N, 1, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        kv = self.to_kv(attn_kv).reshape(B, N_kv, 2, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q = q[0]
        k, v = kv[0], kv[1]
        return q, k, v


# Adaptive Sparse Self-Attention (ASSA)(new3)
class WindowAttention_sparse(nn.Module):
    def __init__(self, dim, num_heads=8, token_projection='linear', qkv_bias=True, qk_scale=None, attn_drop=0.,
                 proj_drop=0., hw_shape=(56, 56)):

        super().__init__()
        self.hw_shape = hw_shape
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.win_h = 8  # 窗口高度
        self.win_w = 8  # 窗口宽度
        self.num_windows = (self.hw_shape[0] // self.win_h) * (self.hw_shape[1] // self.win_w)

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.win_h - 1) * (2 * self.win_w - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.win_h)  # [0,...,Wh-1]
        coords_w = torch.arange(self.win_w)  # [0,...,Ww-1]
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.win_h - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.win_w - 1
        relative_coords[:, :, 0] *= 2 * self.win_w - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)
        trunc_normal_(self.relative_position_bias_table, std=.02)

        if token_projection == 'linear':
            self.qkv = LinearProjection(dim, num_heads, dim // num_heads, bias=qkv_bias)
        else:
            raise Exception("Projection error!")

        self.token_projection = token_projection
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.softmax = nn.Softmax(dim=-1)
        self.relu = nn.ReLU()
        self.w = nn.Parameter(torch.ones(2))

    def forward(self, x, attn_kv=None, mask=None):
        B, N, C = x.shape
        H, W = self.hw_shape

        x = x.view(B, H, W, C)
        x = x.reshape(B, H // self.win_h, self.win_h, W // self.win_w, self.win_w, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, self.win_h * self.win_w, C)

        q, k, v = self.qkv(x)
        attn = (q @ k.transpose(-2, -1)) * self.scale

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.win_h * self.win_w,
            self.win_h * self.win_w,
            -1
        )  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1)  # nH, Wh*Ww, Wh*Ww
        ratio = attn.size(-1) // relative_position_bias.size(-1)
        relative_position_bias = repeat(relative_position_bias, 'nH l c -> nH l (c d)', d=ratio)

        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            mask = repeat(mask, 'nW m n -> nW m (n d)', d=ratio)
            attn = attn.view(B // nW, nW, self.num_heads, N, N * ratio) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N * ratio)
            attn0 = self.softmax(attn)
            attn1 = self.relu(attn) ** 2  # b,h,w,c
        else:
            attn0 = self.softmax(attn)
            attn1 = self.relu(attn) ** 2
        w1 = torch.exp(self.w[0]) / torch.sum(torch.exp(self.w))
        w2 = torch.exp(self.w[1]) / torch.sum(torch.exp(self.w))
        attn = attn0 * w1 + attn1 * w2
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

#特征适配器
class Task_Adaptor(nn.Module):
    def __init__(self):
        super(Task_Adaptor, self).__init__()

        self.MBN6 = MobileBottleneck(inp=256, oup=48, exp=576, se=True, nl='HS', kernel=5, stride=2)
        self.MBN7 = MobileBottleneck(inp=48, oup=96, exp=576, se=True, nl='HS', kernel=5, stride=1)

        self.conv1x1_BN = conv_1x1_bn(inp=96, oup=576, nlin_layer=nn.Hardswish)
        self.GAP = nn.AdaptiveAvgPool2d(1)#将输入特征图的大小缩减到1x1

        self.conv1x1_NBN_1 = nn.Conv2d(in_channels=576, out_channels=1024, kernel_size=1)
        self.hardswish1 = nn.Hardswish()

        self.FC = nn.Linear(1024, 3)
        self.softmax = nn.Softmax (dim= 1)

    def forward(self, x):#任务适配器执行过程
        out = self.MBN6(x)
        out = self.MBN7(out)

        out = self.conv1x1_BN(out)
        out = self.GAP(out)

        out = self.conv1x1_NBN_1(out)
        out = self.hardswish1(out)

        out = nn.Flatten()(out)

        out = self.FC(out)

        out = self.softmax (out )

        return out

class ResnetBlock(nn.Module):
    def __init__(self, dim, padding_type, norm_layer, activation=nn.ReLU(True), use_dropout=False):
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, activation, use_dropout)

    def build_conv_block(self, dim, padding_type, norm_layer, activation, use_dropout):
        conv_block = []#存储卷积块的层
        #第一个卷积层
        p = 0#初始化一个变量 p，用于存储当前卷积层的padding值
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1#卷积层不需要padding
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)#异常

        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p),
                       norm_layer(dim),
                       activation]
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]#添加dropout层，dropout率为0.5
        #第二个卷积层
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p),
                       norm_layer(dim)]

        return nn.Sequential(*conv_block)

    def forward(self, x):
        out = x + self.conv_block(x)
        return out

## AOT with task channel attention
#new2
class AOT_with_TCA(nn.Module):
    def __init__(self, dilate):
        super(AOT_with_TCA, self).__init__()
        self.FC1 = nn.Linear(3, 128)#3个输入通道，128个输出通道
        self.relu = nn.ReLU(True)
        self.FC2 = nn.Linear(128, 256)
        #self.SDRB1 = SmoothDilatedResidualBlock(channel_num=256, dilation=dilate)#创建SmoothDilatedResidualBlock实例
        self.SDRB1 = AOTBlock(dim=256,rates=[1,2,4],norm_layer=nn.InstanceNorm2d)


    def forward(self, x):
        b, c, _, _ = x[0].size()#获取输入特征图 x[0] 的尺寸，b-批次大小，c-通道数
        CA_W = self.relu(self.FC1(x[1]))#计算上下文加权矩阵
        CA_W = torch.nn.Sigmoid()(self.FC2(CA_W)).view(b, c, 1, 1)#展平为四维张量
        out = x[0] * CA_W#加权矩阵和逐个元素相乘，得到加权特征图
        out = out + self.SDRB1(out)#残差块处理加权特征图 out，并将结果添加到 out 中

        return out

class AOTBlock(nn.Module):
    def __init__(self, dim, rates,norm_layer):
        super(AOTBlock, self).__init__()
        self.rates = rates
        self.norm_layer=norm_layer
        self.expansion_conv = nn.Conv2d(192, 256, kernel_size=1)
        for i, rate in enumerate(rates):
            self.__setattr__(
                'block{}'.format(str(i).zfill(2)),
                nn.Sequential(
                    nn.ReflectionPad2d(rate),
                    nn.Conv2d(dim, dim//4, 3, padding=0, dilation=rate),
                    norm_layer(dim//4),#####
                    nn.ReLU(True)))
        self.fuse = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3, padding=0, dilation=1),
            norm_layer(dim),
            nn.ReLU(True)
        )
        self.gate = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3, padding=0, dilation=1),
            norm_layer(dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = [self.__getattr__(f'block{str(i).zfill(2)}')(x) for i in range(len(self.rates))]
        out = torch.cat(out, 1)
        out=self.expansion_conv(out)
        out = self.fuse(out)
        return out

#将输入图像转换为低维特征表示
class Encoder(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=32, n_downsampling=4, norm_layer=nn.BatchNorm2d):
        super(Encoder, self).__init__()
        self.output_nc = output_nc

        model = [nn.ReflectionPad2d(3), nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0),
                 norm_layer(ngf), nn.ReLU(True)]
        ### downsample
        for i in range(n_downsampling):
            mult = 2 ** i#每次下采样，特征数乘以2
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1),
                      norm_layer(ngf * mult * 2), nn.ReLU(True)]

        ### upsample
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)#每次上采样，特征数减半，因此每个上采样层的输出特征数是输入特征数的一半
            model += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2), kernel_size=3, stride=2, padding=1,
                                         output_padding=1),
                      norm_layer(int(ngf * mult / 2)), nn.ReLU(True)]

        model += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, input, inst):#输入特征图和实例标签
        outputs = self.model(input)

        # instance-wise average pooling-使实例中的特征保持一致
        outputs_mean = outputs.clone()
        inst_list = np.unique(inst.cpu().numpy().astype(int))#得到一个包含所有唯一实例标签的列表
        for i in inst_list:
            for b in range(input.size()[0]):
                indices = (inst[b:b + 1] == int(i)).nonzero()  # n x 4（获取 inst[b:b + 1] 中与 int(i) 相等的索引，即属于实例 i 的索引)
                for j in range(self.output_nc):
                    output_ins = outputs[indices[:, 0] + b, indices[:, 1] + j, indices[:, 2], indices[:, 3]]#提取属于实例 i 的特征图块
                    mean_feat = torch.mean(output_ins).expand_as(output_ins)#平均池化+扩展
                    outputs_mean[indices[:, 0] + b, indices[:, 1] + j, indices[:, 2], indices[:, 3]] = mean_feat
        return outputs_mean#包含了每个实例的平均特征

#多尺度判别器
class MultiscaleDiscriminator(nn.Module):
    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.BatchNorm2d,
                 use_sigmoid=False, num_D=3, getIntermFeat=False):
        super(MultiscaleDiscriminator, self).__init__()
        self.num_D = num_D
        self.n_layers = n_layers
        self.getIntermFeat = getIntermFeat#是否获取中间特征图

        for i in range(num_D):
            netD = NLayerDiscriminator(input_nc, ndf, n_layers, norm_layer, use_sigmoid, getIntermFeat)
            if getIntermFeat:
                for j in range(n_layers + 2):
                    setattr(self, 'scale' + str(i) + '_layer' + str(j), getattr(netD, 'model' + str(j)))#允许每个尺度上访问中间特征图
            else:
                setattr(self, 'layer' + str(i), netD.model)#允许在每个尺度上访问整个判别器模型

        self.downsample = nn.AvgPool2d(3, stride=2, padding=(1, 1), count_include_pad=False)#填充的像素不会被包括在计算平均值的过程中

    def singleD_forward(self, model, input):
        if self.getIntermFeat:
            result = [input]#存储模型的中间输出
            for i in range(len(model)):
                result.append(model[i](result[-1]))#处理模型中的一个层或一个块的最后一个元素，并将结果存储在列表中
            return result[1:]#返回列表中第一个元素之外的所有元素
        else:
            return [model(input)]

    def forward(self, input):
        num_D = self.num_D
        result = []#存储模型的输出结果
        input_downsampled = input#存储下采样后的输入图像
        for i in range(num_D):
            if self.getIntermFeat:
                model = [getattr(self, 'scale' + str(num_D - 1 - i) + '_layer' + str(j)) for j in
                         range(self.n_layers + 2)]#允许在每个尺度上获得特征图
            else:
                model = getattr(self, 'layer' + str(num_D - 1 - i))#在每个尺度上访问整个判别器模型
            result.append(self.singleD_forward(model, input_downsampled))#使用 singleD_forward 方法处理当前尺度的模型和输入图像，存在列表中
            if i != (num_D - 1):#不是最后一个尺度
                input_downsampled = self.downsample(input_downsampled)
        return result


#PatchGAN判别器
class NLayerDiscriminator(nn.Module):
    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.BatchNorm2d, use_sigmoid=False, getIntermFeat=False):
        super(NLayerDiscriminator, self).__init__()
        self.getIntermFeat = getIntermFeat
        self.n_layers = n_layers

        kw = 4#存储卷积核的大小
        padw = int(np.ceil((kw - 1.0) / 2))#计算padding值
        sequence = [[nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]]#创建一个初始层

        nf = ndf
        for n in range(1, n_layers):
            nf_prev = nf#存储前一层的特征数
            nf = min(nf * 2, 512)
            sequence += [[
                nn.Conv2d(nf_prev, nf, kernel_size=kw, stride=2, padding=padw),
                norm_layer(nf), nn.LeakyReLU(0.2, True)
            ]]

        nf_prev = nf
        nf = min(nf * 2, 512)
        sequence += [[
            nn.Conv2d(nf_prev, nf, kernel_size=kw, stride=1, padding=padw),
            norm_layer(nf),
            nn.LeakyReLU(0.2, True),
            nn.Dropout(0.7)
        ]]

        sequence += [[nn.Conv2d(nf, 1, kernel_size=kw, stride=1, padding=padw)]]

        if use_sigmoid:
            sequence += [[nn.Sigmoid()]]#将判别器的输出转换为概率值

        if getIntermFeat:
            for n in range(len(sequence)):
                setattr(self, 'model' + str(n), nn.Sequential(*sequence[n]))#允许在每个层上访问中间特征图
        else:
            sequence_stream = []#用于存储顺序模块
            for n in range(len(sequence)):
                sequence_stream += sequence[n]
            self.model = nn.Sequential(*sequence_stream)

    def forward(self, input):
        if self.getIntermFeat:
            res = [input]
            for n in range(self.n_layers + 2):
                model = getattr(self, 'model' + str(n))#取模型中的第 n 个元素
                res.append(model(res[-1]))#使用模型中的第 n 个元素处理 res 列表中的最后一个元素
            return res[1:]
        else:
            return self.model(input)

#RIGB
class ResidualImage(torch.nn.Module):
    def __init__(self):
        super(ResidualImage, self).__init__()
        self.conv1 = torch.nn.Conv2d(3, 64, 3, 1, padding=1)
        self.conv2 = torch.nn.Conv2d(64, 64, 1, 1, padding=0)
        self.res1 = ResnetBlock(64, 'zero', nn.InstanceNorm2d)#zero填充
        #self.res1 = AOTBlock(dim=64, rates=[1,2,4], norm_layer=nn.InstanceNorm2d)  # zero填充,

        self.conv3 = torch.nn.Conv2d(64, 64, 3, 1, padding=1)
        self.conv4 = torch.nn.Conv2d(64, 64, 1, 1, padding=0)
        self.res2 = ResnetBlock(64, 'zero', nn.InstanceNorm2d)

        self.conv5 = torch.nn.Conv2d(64, 1, 1, 1, padding=0)

    def forward(self, X):
        x = self.conv1(X)
        x = nn.InstanceNorm2d(64)(x)
        x = nn.LeakyReLU(negative_slope=0.3)(x)
        x = self.conv2(x)
        x = nn.InstanceNorm2d(64)(x)
        x = nn.LeakyReLU(negative_slope=0.3)(x)
        x = self.res1(x)
        x = self.conv3(x)
        x = nn.InstanceNorm2d(64)(x)
        x = nn.LeakyReLU(negative_slope=0.3)(x)
        x = self.conv4(x)
        x = nn.InstanceNorm2d(64)(x)
        x = nn.LeakyReLU(negative_slope=0.3)(x)
        x = self.res2(x)

        x = self.conv5(x)
        return x


from torchvision import models


class Vgg19(torch.nn.Module):
    def __init__(self, requires_grad=False):
        super(Vgg19, self).__init__()
        vgg_pretrained_features = models.vgg19(pretrained=True).features#从预训练的VGG中获取特征提取部分
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        self.slice5 = torch.nn.Sequential()
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])#将VGG19特征提取部分的第一个和第二个层添加到 self.slice1 顺序模块中
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])#3-7层
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])#8-12层
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])#13-20层
        for x in range(21, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])#21-29层
        if not requires_grad:#不需要梯度，防止反向传播过程中更新这些参数
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, X):
        h_relu1 = self.slice1(X)
        h_relu2 = self.slice2(h_relu1)
        h_relu3 = self.slice3(h_relu2)
        h_relu4 = self.slice4(h_relu3)
        h_relu5 = self.slice5(h_relu4)
        out = [h_relu1, h_relu2, h_relu3, h_relu4, h_relu5]
        return out