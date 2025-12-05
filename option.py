import argparse
import os
from torch import float16

method_model_dict = {
    # 'URPC': 'URPC',
    'UAC_MCL': 'UAC_MCL',
    # 'UA-MT': 'ResNet50',
    # 'PolypMix': 'PolypUU',
    # 'FRCNet':'ResNet50_FRCNet',
    # 'SAMT_PCL':'ResNet50_SAMT_PCL',
    # 'BMT_DCCL':'ResNet50_SAMT_PCL',
    # 'SupOnly':'ResNet50_SupOnly'
    # 'MLF':'ResNet50_MLF'
}

parse = argparse.ArgumentParser(description='PyTorch Polyp Segmentation')

"-------------------data option--------------------------"
parse.add_argument('--root', type=str, default='data')
parse.add_argument('--dataset', type=str, default='kvasir_SEG')
parse.add_argument('--train_data_dir', type=str, default='Train')
parse.add_argument('--test_data_dir', type=str, default='Test')


"-------------------testing option-----------------------"
parse.add_argument('--select_checkpoint', type=str, default=None)
parse.add_argument('--save_result', type=str, default='results')
parse.add_argument('--save_image', type=bool, default=True)

"-------------------training option-----------------------"
parse.add_argument('--checkpoints', type=str, default='checkpoints')
parse.add_argument('--pretrain', type=str, default=None, help='use pretrained model weight, default: None')
parse.add_argument('--suffix', type=str, default='normal')
parse.add_argument('--shuffle', type=str, default=True)
parse.add_argument('--memory', type=str, default=True)
parse.add_argument('--method', type=str, default='UAC_MCL', help='Train Method')
parse.add_argument('--expID', type=int, default=8888)
parse.add_argument('--load_ckpt', type=str, default='checkpoint_best')
parse.add_argument('--nEpoch', type=int, default=300)
parse.add_argument('--batch_size', type=float, default=8)
parse.add_argument('--num_workers', type=int, default=16)
parse.add_argument('--use_gpu', type=bool, default=True)
parse.add_argument('--gpu_id', type=int, default=0)
parse.add_argument('--model', type=str, default='UAC_MCL')
parse.add_argument('--ckpt_period', type=int, default=10)

"-------------------optimizer option-----------------------"
parse.add_argument('--lr', type=float, default=1e-3)
parse.add_argument('--weight_decay', type=float, default=1e-5)
parse.add_argument('--mt', type=float, default=0.9)
parse.add_argument('--power', type=float, default=0.9)
parse.add_argument('--num_class', type=int, default=2)


"-------------------label and unlabeled-----------------------"
parse.add_argument('--label_mode', type=str, default='percentage', help='percentage or number')
parse.add_argument('--labeled_bs', type=int, default=4, help='labeled_batch_size')
parse.add_argument('--labeled_perc', type=int, default=25, help='percentage of labeled')
parse.add_argument('--labeled_num', type=int, default=90, help='min number of labeled')

"-------------------costs-----------------------"
parse.add_argument('--ema_decay', type=float, default=0.99, help='ema_decay')
parse.add_argument('--consistency', type=float, default=0.1, help='consistency')
parse.add_argument('--consistency_rampup', type=float, default=200, help='consistency_rampup')

"-------------------Test Visualization-----------------------"
parse.add_argument('--image_path', type=str, default=None, help='test image path')

opt = parse.parse_args()


def update_dataset(dataset_name=None):
    if dataset_name is not None:
        opt.dataset = dataset_name
    opt.train_data_dir = opt.dataset + '/Train'
    opt.valid_data_dir = opt.dataset + '/Valid'
    opt.test_data_dir = opt.dataset + '/Test'


update_dataset()
