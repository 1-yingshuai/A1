import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'
import torch
from torch import nn
from torchvision.models import inception_v3
import re

import multiprocessing
import numpy as np
import glob as gb
import os
from scipy import linalg
from utility.datasetutil import *
import matplotlib.pyplot as plt
import csv
from tqdm import tqdm
plt.ion()

def to_cuda(elements):
    """
    Transfers elements to cuda if GPU is available
    Args:
        elements: torch.tensor or torch.nn.module
        --
    Returns:
        elements: same as input on GPU memory, if available
    """
    if torch.cuda.is_available():
        return elements.cuda()
    return elements


class PartialInceptionNetwork(nn.Module):

    def __init__(self, transform_input=True):
        super().__init__()
        self.inception_network = inception_v3(pretrained=True)
        self.inception_network.Mixed_7c.register_forward_hook(self.output_hook)
        self.transform_input = transform_input

    def output_hook(self, module, input, output):
        # N x 2048 x 8 x 8
        self.mixed_7c_output = output

    def forward(self, x):
        """
        Args:
            x: shape (N, 3, 299, 299) dtype: torch.float32 in range 0-1
        Returns:
            inception activations: torch.tensor, shape: (N, 2048), dtype: torch.float32
        """
        assert x.shape[1:] == (3, 299, 299), "Expected input shape to be: (N,3,299,299)" + \
                                             ", but got {}".format(x.shape)#检查输入数据的形状，确保它符合预期
        x = x * 2 - 1  # Normalize to [-1, 1]

        # Trigger output hook
        self.inception_network(x)

        # Output: N x 2048 x 1 x 1
        activations = self.mixed_7c_output#从Mixed_7c层捕获输出
        activations = torch.nn.functional.adaptive_avg_pool2d(activations, (1, 1))
        activations = activations.view(x.shape[0], 2048)
        return activations


def get_activations(images, batch_size):
    """
    Calculates activations for last pool layer for all iamges
    --
        Images: torch.array shape: (N, 3, 299, 299), dtype: torch.float32
        batch size: batch size used for inception network
    --
    Returns: np array shape: (N, 2048), dtype: np.float32 这个numpy数组包含了所有图像在Inception网络最后一个池化层的激活值
    """
    assert images.shape[1:] == (3, 299, 299), "Expected input shape to be: (N,3,299,299)" + \
                                              ", but got {}".format(images.shape)#检查形状是否符合预期

    num_images = images.shape[0]
    inception_network = PartialInceptionNetwork()
    inception_network = to_cuda(inception_network)
    inception_network.eval()#将网络设置为评估模式
    n_batches = int(np.ceil(num_images / batch_size))
    inception_activations = np.zeros((num_images, 2048), dtype=np.float32)#计算每个批次的激活值，将其保存到之前初始化的numpy数组中
    with tqdm(total=num_images, desc='Processing images', unit='img') as pbar:
        for batch_idx in range(n_batches):
            start_idx = batch_size * batch_idx
            end_idx = batch_size * (batch_idx + 1)

            ims = images[start_idx:end_idx]#从原始图像数组中切出当前批次的数据
            ims = to_cuda(ims)#将PyTorch张量转移到GPU上
            activations = inception_network(ims)
            activations = activations.detach().cpu().numpy()#将激活值从计算图中分离出来，转移到CPU上，并将其转换为NumPy数组
            assert activations.shape == (ims.shape[0], 2048), "Expexted output shape to be: {}, but was: {}".format(
                (ims.shape[0], 2048), activations.shape)#预期形状为当前批次图像的数量乘以每个图像的激活值数量
            inception_activations[start_idx:end_idx, :] = activations
            pbar.update(ims.shape[0])  # 更新进度######
        return inception_activations


def calculate_activation_statistics(images, batch_size):
    """Calculates the statistics used by FID
    Args:
        images: torch.tensor, shape: (N, 3, H, W), dtype: torch.float32 in range 0 - 1
        batch_size: batch size to use to calculate inception scores
    Returns:
        mu:     mean over all activations from the last pool layer of the inception model
        sigma:  covariance matrix over all activations from the last pool layer
                of the inception model.
    """
    act = get_activations(images, batch_size)
    mu = np.mean(act, axis=0)#Inception模型最后一个池化层对所有图像激活的平均值，axis=0表示沿着第一个维度（图像维度）计算平均值，结果是一个形状为(2048,)的数组，表示每个激活特征的平均值
    sigma = np.cov(act, rowvar=False)#Inception模型最后一个池化层对所有图像激活的协方差矩阵，行代表激活值，列代表激活特征
    return mu, sigma

def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Numpy implementation of the Frechet Distance.
    The Frechet distance between two multivariate Gaussians X_1 ~ N(mu_1, C_1)
    and X_2 ~ N(mu_2, C_2) is
            d^2 = ||mu_1 - mu_2||^2 + Tr(C_1 + C_2 - 2*sqrt(C_1*C_2)).

    Stable version by Dougal J. Sutherland.
    Params:
    -- mu1 : Numpy array containing the activations of the pool_3 layer of the
             inception net ( like returned by the function 'get_predictions')
             for generated samples.
    -- mu2   : The sample mean over activations of the pool_3 layer, precalcualted
               on an representive data set.
    -- sigma1: The covariance matrix over activations of the pool_3 layer for
               generated samples.
    -- sigma2: The covariance matrix over activations of the pool_3 layer,
               precalcualted on an representive data set.
    Returns:
    --   : The Frechet Distance.
    """

    mu1 = np.atleast_1d(mu1)#生成样本
    mu2 = np.atleast_1d(mu2)#真实样本

    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, "Training and test mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "Training and test covariances have different dimensions"

    diff = mu1 - mu2
    # product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)#两个协方差矩阵的乘积平方根
    if not np.isfinite(covmean).all():
        msg = "fid calculation produces singular product; adding %s to diagonal of cov estimates" % eps#警告
        #warnings.warn(msg)
        offset = np.eye(sigma1.shape[0]) * eps#创建形状相同的单位矩阵，并将其乘以小常数eps，以创建对角线上的偏移量
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):#检查是否有复数
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):#检查虚部是否接近于0
            m = np.max(np.abs(covmean.imag))
            raise ValueError("Imaginary component {}".format(m))
        covmean = covmean.real#如果是虚数，但虚部可以忽略，则只保留实部

    tr_covmean = np.trace(covmean)#计算矩阵的迹

    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
    #返回FID = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1*sigma2))，距离越近，生成图像的质量越高



def preprocess_image(im):
    """Resizes and shifts the dynamic range of image to 0-1
    Args:
        im: np.array, shape: (H, W, 3), dtype: float32 between 0-1 or np.uint8
    Return:
        im: torch.tensor, shape: (3, 299, 299), dtype: torch.float32 between 0-1
    """
    assert im.shape[2] == 3#维度
    assert len(im.shape) == 3#维度长度
    if im.dtype == np.uint8:#0-255
        im = im.astype(np.float32) / 255
    im = cv2.resize(im, (299, 299))
    im = np.rollaxis(im, axis=2)#形状变为（3，299，299）
    im = torch.from_numpy(im)#将numpy转换为torch
    assert im.max() <= 1.0
    assert im.min() >= 0.0
    assert im.dtype == torch.float32
    assert im.shape == (3, 299, 299)

    return im


def preprocess_images(images, use_multiprocessing):
    """Resizes and shifts the dynamic range of image to 0-1
    Args:
        images: np.array, shape: (N, H, W, 3), dtype: float32 between 0-1 or np.uint8
        use_multiprocessing: If multiprocessing should be used to pre-process the images
    Return:
        final_images: torch.tensor, shape: (N, 3, 299, 299), dtype: torch.float32 between 0-1
    """
    if use_multiprocessing:#是否使用多进程来预处理图像
        with multiprocessing.Pool(multiprocessing.cpu_count()) as pool:
            jobs = []#存储异步执行的任务
            for im in images:
                job = pool.apply_async(preprocess_image, (im,))
                jobs.append(job)
            final_images = torch.zeros(images.shape[0], 3, 299, 299)#初始化为一个pytorch张量
            for idx, job in enumerate(jobs):#遍历所有异步任务
                im = job.get()
                final_images[idx] = im  # job.get()
    else:
        final_images = torch.stack([preprocess_image(im) for im in images], dim=0)#使用列表推导式遍历所有图像，并使用preprocess_image函数预处理它们，然后将结果堆叠成一个PyTorch张量
    assert final_images.shape == (images.shape[0], 3, 299, 299)
    assert final_images.max() <= 1.0
    assert final_images.min() >= 0.0
    assert final_images.dtype == torch.float32
    return final_images#返回图像张量


def calculate_fid(images1, images2, use_multiprocessing, batch_size):
    """ Calculate FID between images1 and images2
    Args:
        images1: np.array, shape: (N, H, W, 3), dtype: np.float32 between 0-1 or np.uint8
        images2: np.array, shape: (N, H, W, 3), dtype: np.float32 between 0-1 or np.uint8
        use_multiprocessing: If multiprocessing should be used to pre-process the images
        batch size: batch size used for inception network
    Returns:
        FID (scalar)
    """
    images1 = preprocess_images(images1, use_multiprocessing)
    images2 = preprocess_images(images2, use_multiprocessing)
    mu1, sigma1 = calculate_activation_statistics(images1, batch_size)
    mu2, sigma2 = calculate_activation_statistics(images2, batch_size)
    fid = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
    return fid

#加载图像
def load_images(image_paths,size):
    """ Loads all .png or .jpg images from a given path
    Warnings: Expects all images to be of same dtype and shape.
    Args:
        path: relative path to directory
    Returns:
        final_images: np.array of image dtype and shape.
    """

    first_image = cv2.imread(image_paths[0])
    W, H = first_image.shape[:2]# 获取第一个图像的宽度和高度
    image_paths.sort()#对图像路径进行排序，以便在预处理时保持顺序一致
    image_paths = image_paths
    final_images = np.zeros((len(image_paths), size[1], size[0], 3), dtype=first_image.dtype)#创建一个NumPy数组，用于存储所有加载的图像
    for idx, impath in enumerate(image_paths):
        im = cv2.imread(impath)
        im = cv2.resize(im,size)
        im = im[:, :, ::-1]  # 从BGR格式转换为RGB格式
        assert im.dtype == final_images.dtype
        final_images[idx] = im#将当前图像存储到final_images数组中
    return final_images

def load_fid_from_csv(file_path):
    fid_values = []
    epochs = []
    with open(file_path, 'r') as file:
        reader = csv.reader(file)
        next(reader)  # 跳过表头
        for row in reader:
            epochs.append(int(row[0]))  # 假设第一列是 Epoch
            fid_values.append(float(row[1]))  # 假设第二列是 FID 值
    return fid_values, epochs

def writecsv(file_path, data):
    with open(file_path, 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(data)

if __name__ == "__main__":
    from optparse import OptionParser

    parser = OptionParser()
    parser.add_option("--p1", "--path1", dest="path1",
                      help="Path to directory containing the real images")#添加一个命令行选项--p1或--path1，用于指定包含真实图像的目录路径
    parser.add_option("--p2", "--path2", dest="path2",
                      help="Path to directory containing the generated images")# 添加一个命令行选项--p2或--path2，用于指定包含生成图像的目录路径
    parser.add_option("--multiprocessing", dest="use_multiprocessing",
                      help="Toggle use of multiprocessing for image pre-processing. Defaults to use all cores",
                      default=False,
                      action="store_true")#控制是否使用多进程
    parser.add_option("-b", "--batch-size", dest="batch_size",
                      help="Set batch size to use for InceptionV3 network",
                      type=int)

    options, _ = parser.parse_args()
    options.batch_size=4



    assert options.batch_size is not None, "--batch_size is an required option"

    real_img_dir = 'datasets/HKPU_1st_FOLD'
    paths1 = gb.glob(os.path.join(real_img_dir, '*', '0_*'))
    #paths1 = glob('datasets/HKPU_1st_FOLD /', '*/0_*')  # center image만 가져옴
    # paths2 = glob('Datasets/images/t2_kj/', '*/0_*')  # center image만 가져옴
    
    # print(paths1)

    Apath=paths1
    train_output_dir = 'outputs/HKPU_A_ablation_TA5/trainputput8'
    BSET_folders = gb.glob(os.path.join(train_output_dir, '*VAL_generated*'))
    #BSET_folders = glob('outputs/HKPU_A_ablation_TA5/trainputput8','*VAL_generated*')

    # 初始化实时图表
    plt.figure(figsize=(10, 5))
    ax = plt.gca()
    line, = ax.plot([], [], 'b-o')
    plt.xlabel('Epoch')
    plt.ylabel('FID Score')
    plt.title('Real-time FID Score Trend')
    plt.grid(True)
    plt.show(block=False)

    fid_history = []
    epoch_history = []

    # 在循环中添加可视化
    for idx, folder in enumerate(tqdm(BSET_folders, desc='Evaluating epochs')):
        epoch = re.sub(r'[^0-9]', '', folder.split('/')[-1])  # 使用正则表达式去除文件夹名称中的非数字字符，并将剩余的部分作为epoch变量
        print(epoch)
        paths3 = gb.glob(os.path.join(folder, '0_*'))  # 中心图像匹配
        #paths3 = glob(folder, '*/0_*')  # 中心图像
        # paths4 = glob('Datasets/images/t2_enlighten_test/', '*/0_*')  # center image

        Bpath = paths3

        images1 = load_images(Apath, (180, 70))
        images2 = load_images(Bpath, (180, 70))
        # 计算并记录FID
        fid_value = calculate_fid(images1, images2, options.use_multiprocessing, options.batch_size)
        print(f"\nEpoch {epoch} FID: {fid_value:.2f}")

        # 更新实时图表
        fid_history.append(fid_value)
        epoch_history.append(int(epoch))

        line.set_xdata(epoch_history)
        line.set_ydata(fid_history)
        ax.relim()
        ax.autoscale_view()
        plt.draw()
        plt.pause(0.1)  # 短暂暂停让图表更新

        # 保存阶段性结果
        plt.savefig('realtime_FID_trend.png')
        writecsv('HKPU_1st_FID_valid.csv', [epoch, fid_value])

    # 最终保存图表
    plt.savefig('final_FID_trend.png')
    plt.close()
    # print(BSET_folders)



"""  
    for idx,folder in enumerate(BSET_folders):
        
        epoch = re.sub(r'[^0-9]', '', folder.split('/')[-1])#使用正则表达式去除文件夹名称中的非数字字符，并将剩余的部分作为epoch变量
        print(epoch)

        paths3 = glob(folder, '*/0_*')  # 中心图像
        # paths4 = glob('Datasets/images/t2_enlighten_test/', '*/0_*')  # center image

        Bpath=paths3

        images1 = load_images(Apath,(180,70))
        images2 = load_images(Bpath,(180,70))
        
        fid_value = calculate_fid(images1, images2, options.use_multiprocessing, options.batch_size)
        print(fid_value)
        
        writecsv('HKPU_1st_FID_valid.csv',[epoch, fid_value])

        # 加载 fid 值和对应的 epoch
        fid_values, epochs = load_fid_from_csv('HKPU_1st_FID_valid.csv')

        # 绘制折线图
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, fid_values, marker='o', color='blue', linestyle='-')
        plt.xlabel('Epoch')
        plt.ylabel('FID Score')
        plt.title('FID Score Trend')
        plt.grid(True)
        plt.xticks(epochs)
        plt.savefig('FID_Trend.png')  # 保存图表
        plt.show()
"""