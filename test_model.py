import torch
from tqdm import tqdm
from PIL import Image
from option import opt
from option import method_model_dict
from utils.metrics import evaluate
import datasets
from torch.utils.data import DataLoader
from utils.common import generate_model
from utils.metrics import Metrics
import os
import numpy as np
import random
import copy
import time
import sys
import importlib
importlib.reload(sys)
from prettytable import PrettyTable




def test(option):
    # cuda device
    if option.use_gpu:
        torch.cuda.set_device(option.gpu_id)
    gt_save_path = os.path.join(
        option.checkpoints,
        f"{option.dataset}_{option.suffix}",
        f'{option.method}_{option.model}',
        f'exp{option.expID}',
        f"{option.labeled_perc}%"

    )
    print(f"gt_save_path: {gt_save_path}")

    def worker_init_fn(worker_id):
        seed = option.expID + worker_id
        random.seed(seed)
        np.random.seed(seed + 1)
        torch.manual_seed(seed + 2)
        torch.cuda.manual_seed_all(seed + 3)
        os.environ['PYTHONHASHSEED'] = str(seed + 4)
    os.makedirs(gt_save_path, exist_ok=True)

    eval_path = os.path.join(option.checkpoints,
        f"{option.dataset}_{option.suffix}",
        f'{option.method}_{option.model}',
        f'exp{option.expID}',
        f"{option.labeled_perc}%")
    os.makedirs(eval_path, exist_ok=True)
    print(f"eval_path:{eval_path}")

    log_file_path = os.path.join(eval_path, f'{option.dataset}_eval_v2_exp{option.expID}.txt')

    print('loading data......')
    test_data = getattr(datasets, option.dataset)(option.root, option.test_data_dir, mode='test')
    test_dataloader = DataLoader(test_data, batch_size=1, shuffle=False, num_workers=option.num_workers,worker_init_fn = worker_init_fn)
    total_batch = int(len(test_data) / 1)

    # metrics_logger initialization
    metrics = Metrics(
        [
            'recall', 'specificity', 'precision', 'Dice', 'F2', 'ACC_overall', 'IoU_poly', 'IoU_bg', 'IoU_mean',
        ]
    )

    metrics_table = PrettyTable(['Method'] + [f'{k} (%)' for k in metrics.metrics.keys()])
    if option.save_image:
        for idx, data in tqdm(enumerate(test_dataloader), total=total_batch):
            indices, img, gts = data['id'], data['image'], data['label']
            img = img.cpu().squeeze(0).permute(1, 2, 0).numpy()
            img = (img * 255).astype(np.uint8)
            img = Image.fromarray(img, mode='RGB')
            img.save(os.path.join(gt_save_path, f"{idx:03d}_{0:02d}_image.png"))

            gts = gts.cpu().squeeze(0).permute(1, 2, 0).numpy()
            gts = (gts * 255).astype(np.uint8).squeeze(2)
            gts = Image.fromarray(gts, mode='L')
            gts.save(os.path.join(gt_save_path, f"{idx:03d}_{1:02d}_gt.png"))

    total_metrics = dict()
    total_inference_time = dict()
    for model_index, method_name in enumerate(method_model_dict.keys()):
        option.method = method_name
        option.model = method_model_dict[method_name]
        load_ckpt_path = os.path.join(
            option.checkpoints,
            f"{option.dataset}_{option.suffix}",
            f'{option.method}_{option.model}',
            f'exp{option.expID}',
            f"{option.labeled_perc}%",
            f'{option.load_ckpt}.pth'
        )
        print(f"load_ckpt_path: {load_ckpt_path}")
        if not os.path.isfile(load_ckpt_path):
            continue

        model = generate_model(option)
        model.eval()


        metrics.clean()
        inference_time = list()
        with torch.no_grad():

            for idx, data in tqdm(enumerate(test_dataloader), total=total_batch):

                indices, img, gts = data['id'], data['image'], data['label']

                if option.use_gpu:
                    img = img.cuda()
                    gts = gts.cuda()

                start_inference_time = time.time_ns()

                output_prob, feats, _, _, _, _ = model(img)

                output = torch.argmax(output_prob, dim=1, keepdim=True)
                metrics.update(**evaluate(output, gts))

                if isinstance(output, (list, tuple)):
                    pred_gt = output[0]
                    pred_gt = pred_gt.round().float()
                else:
                    pred_gt = output
                    pred_gt = pred_gt.round().float()

                end_inference_time = time.time_ns()
                inference_time.append((end_inference_time - start_inference_time) * 1e-9)

                if option.save_image:
                    pred_gt = pred_gt.cpu().squeeze(0).permute(1, 2, 0).numpy()
                    pred_gt = (pred_gt * 255).astype(np.uint8).squeeze(2)
                    pred_gt = Image.fromarray(pred_gt, mode='L')
                    pred_gt.save(os.path.join(gt_save_path, f"{idx:03d}_{model_index + 2:02d}_{method_name}.png"))

        metrics_result = metrics.mean()
        metrics_table.add_row([method_name] + [f'{v * 100:.2f}' for k, v in metrics_result.items()])

        total_metrics[method_name] = copy.deepcopy(metrics.metrics)
        total_inference_time[method_name] = copy.deepcopy(inference_time)





    with open(log_file_path, 'w') as f:
        f.write(str(metrics_table))
        f.write('\n\n')
        f.close()

    time_path = os.path.join(
        eval_path,
        f'inference_time_v2_exp{option.expID}.log'
    )

    with open(time_path, 'w') as f:
        max_name_length = max([len(name) for name in total_inference_time.keys()])

        table = PrettyTable(['type'] + list(total_inference_time.keys()))
        table.add_row(['inference time (s)'] + [f'{np.mean(v):.6f}' for k, v in total_inference_time.items()])
        table.add_row(['inference time (min)'] + [f'{np.mean(v) / 60:.6f}' for k, v in total_inference_time.items()])
        table.add_row(['inference time (h)'] + [f'{np.mean(v) / 3600:.6f}' for k, v in total_inference_time.items()])

        f.write(str(table))

        f.write('\n\n')
        f.write(
            '\n'.join(
                [
                    f"{k:^{max_name_length}s}:{', '.join([f'{val:2.6f}s' for val in v])}"
                    for k, v in total_inference_time.items()
                ]
            )
        )


if __name__ == '__main__':
    print('--- EndoscopicSeg Test---')
    test(opt)
    print('Done')

