import os
import time
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
import torch.nn.functional as F
import torch.nn as nn
import random
import numpy as np
from tqdm import tqdm
import datasets
from utils.metrics import evaluate
from option import opt, method_model_dict
from utils.common import generate_model, TwoStreamBatchSampler, set_seed
from utils.loss import BceDiceLoss, BCELoss1
from utils.metrics import Metrics
from utils import ramps
import warnings


def get_current_consistency_weight(e, consistency, consistency_rampup):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return consistency * ramps.sigmoid_rampup(e, consistency_rampup)


def update_ema_variables(model, ema_model, alpha, global_step):
    # Use the true average until the exponential average is more correct
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)



def valid_evaluate(model, train_dataloader, total_batch, use_gpu):
    model.eval()

    # Metrics_logger initialization
    metrics = Metrics(['recall', 'specificity', 'precision', 'Dice', 'F2',
                       'ACC_overall', 'IoU_poly', 'IoU_bg', 'IoU_mean'])

    with torch.no_grad():
        for batch_idx, data in tqdm(enumerate(train_dataloader), total=total_batch):
            img, gt = data['image'], data['label']

            if use_gpu:
                img = img.cuda()
                gt = gt.cuda()

            output_prob, _ , _, _, _, _ = model(img)
            output_prob_final = torch.argmax(output_prob, dim=1, keepdim=True)
            metrics.update(**evaluate(output_prob_final, gt))

    metrics_result = metrics.mean()

    return metrics_result




def train(option):
    # set random seed
    set_seed(option.expID)

    # cuda device
    if option.use_gpu:
        torch.cuda.set_device(option.gpu_id)

    pixel_classes = 2
    memory_size = 100
    dim = 256

    if option.memory:
        segment_queue = torch.zeros(pixel_classes, memory_size, dim)
        segment_queue_ptr = torch.zeros(pixel_classes, dtype=torch.long)
        segment_queue_full = torch.zeros(pixel_classes, dtype=torch.long)

    def _dequeue_and_enqueue(keys, labels):
        batch_size = keys.shape[0]
        feat_dim = keys.shape[1]

        labels = torch.nn.functional.interpolate(labels, (keys.shape[2], keys.shape[3]), mode='nearest')
        for bs in range(batch_size):
            this_feat = keys[bs].contiguous().view(feat_dim, -1)
            this_label = labels[bs].contiguous().view(-1)
            this_label_ids = torch.unique(this_label)
            this_label_ids = [x for x in this_label_ids if x >= 0]
            for lb in this_label_ids:
                idxs = (this_label == lb).nonzero()
                lb = int(lb.item())
                # segment enqueue and dequeue
                feat = torch.mean(this_feat[:, idxs], dim=1).squeeze(1)
                ptr = int(segment_queue_ptr[lb])
                segment_queue[lb, ptr, :] = nn.functional.normalize(feat.view(-1), p=2, dim=0)
                segment_queue_ptr[lb] = (segment_queue_ptr[lb] + 1) % memory_size
                if segment_queue_ptr[lb] == 0:
                    segment_queue_full[lb] = 1
    # load data
    train_data = getattr(datasets, option.dataset)(option.root, option.train_data_dir, mode='train')

    total_num = len(train_data)

    if option.label_mode == 'percentage':
        labeled_num = round(total_num * option.labeled_perc / 100)
    else:
        labeled_num = option.labeled_num

    print(
        f"Total training images: {total_num}, "
        f"labelled images: {labeled_num}, "
        f"labelled/total: {labeled_num / total_num * 100:.2f}%"
    )

    def worker_init_fn(worker_id):
        seed = option.expID + worker_id
        random.seed(seed)
        np.random.seed(seed + 1)
        torch.manual_seed(seed + 2)
        torch.cuda.manual_seed_all(seed + 3)
        os.environ['PYTHONHASHSEED'] = str(seed + 4)
    batch_sampler = TwoStreamBatchSampler(
        total_num, labeled_num, option.labeled_bs, option.batch_size - option.labeled_bs, shuffle=option.shuffle
    )
    train_dataloader = DataLoader(train_data, batch_sampler=batch_sampler, shuffle=False,
                                  num_workers=option.num_workers,worker_init_fn = worker_init_fn)

    valid_data = getattr(datasets, option.dataset)(option.root, option.valid_data_dir, mode='valid')
    valid_dataloader = DataLoader(valid_data, batch_size=1, shuffle=False,num_workers=option.num_workers,worker_init_fn = worker_init_fn)
    val_total_batch = len(valid_data)

    option.model = method_model_dict[option.method]
    model = generate_model(option)
    ema_model = generate_model(option, ema=True)
    model.train()

    # load optimizer and scheduler
    optimizer = torch.optim.SGD(model.parameters(), lr=option.lr, momentum=option.mt, weight_decay=option.weight_decay)
    scheduler = LambdaLR(optimizer, lambda e: 1.0 - pow((e / option.nEpoch), option.power))

    if option.use_gpu:
        criterion = BceDiceLoss().cuda()
    else:
        criterion = BceDiceLoss()


    # train
    print('Start training')
    print('---------------------------------\n')

    os.makedirs(
        os.path.join(
            option.checkpoints,
            f"{option.dataset}_{option.suffix}",
            f'{option.method}_{option.model}',
            f'exp{option.expID}',
            f"{option.labeled_perc}%"
        ),
        exist_ok=True
    )

    train_param_path = os.path.join(
        option.checkpoints,
        f"{option.dataset}_{option.suffix}",
        f'{option.method}_{option.model}',
        f'exp{option.expID}',
        f"{option.labeled_perc}%",
        'train_param.log'
    )

    with open(train_param_path, 'w') as f:
        f.write('\n'.join([f'{k}:{v}' for k, v in vars(option).items()]))
        f.close()

    iter_num = 0

    best_performance = 0.0
    best_epoch = 1
    best_metrics = {}
    # time
    epoch_time = list()
    batch_time = list()


    for epoch in range(option.nEpoch):
        start_epoch_time = time.time_ns()
        print(f"{'-' * 20} Epoch: {epoch + 1}, Method: {option.method}, Dataset: {option.dataset} {'-' * 20}")
        model.train()
        total_batch = int(
        labeled_num / option.labeled_bs)
        progress_bar = tqdm(enumerate(train_dataloader), total=total_batch)
        for batch_idx, data in progress_bar:

            start_batch_time = time.time_ns()

            images,s_input, gts =data['input'], data['s_input'],data['label']
            labeled_img = images[:option.labeled_bs]
            unlabeled_img = images[option.labeled_bs:]
            unlabeled_s_img = s_input[option.labeled_bs:]


            if option.use_gpu:
                gts = gts.cuda()
                labeled_img = labeled_img.cuda()
                unlabeled_img = unlabeled_img.cuda()
                unlabeled_s_img = unlabeled_s_img.cuda()
            with torch.no_grad():
                ema_pred_gt_prob, ema_feat,ema_pred_gt_prob_2, ema_pred_gt_prob_3, ema_pred_gt_prob_4, ema_pred_gt_prob_5 = ema_model(unlabeled_img)  # 教师模型
                pred2 = torch.argmax(ema_pred_gt_prob, dim=1, keepdim=True).to(torch.float)
                pred2_d = F.interpolate(pred2, (ema_feat.shape[2], ema_feat.shape[3]), mode='nearest')
                conf = ema_pred_gt_prob.max(dim=1, keepdim=True)[0]
                entropy_teacher = -torch.sum(ema_pred_gt_prob * torch.log(ema_pred_gt_prob + 1e-6), dim=-3,
                                             keepdim=True)

                teacher_threshold = 20 * (1 + epoch / option.nEpoch)
                quantile_teacher = torch.quantile(entropy_teacher.flatten(1),
                                                  teacher_threshold / 100, dim=1)

                quantile_teacher_1 = quantile_teacher.view(entropy_teacher.shape[0], 1, 1, 1)
                indexes_teacher = (entropy_teacher < quantile_teacher_1)  # b 1 H W
                certainty_mask = indexes_teacher & (conf >= 0.7)
                uncertainty_mask = (~certainty_mask)
                pred2[uncertainty_mask] = -1
            certainty_pseudo = torch.cat([gts[:option.labeled_bs], pred2], dim=0)

            input_batch = torch.cat([labeled_img, unlabeled_s_img], dim=0)

            out_prob, out_feat, out_prob_2, out_prob_3, out_prob_4, out_prob_5 = model(input_batch)


            label_pred_gt_prob = out_prob[:option.labeled_bs]
            labeld_pred_gt_prob_2 = out_prob_2[:option.labeled_bs]
            labeld_pred_gt_prob_3 = out_prob_3[:option.labeled_bs]
            labeld_pred_gt_prob_4 = out_prob_4[:option.labeled_bs]
            labeld_pred_gt_prob_5 = out_prob_5[:option.labeled_bs]
            labeld_pred_gt_prob_2 = F.interpolate(labeld_pred_gt_prob_2, size=(label_pred_gt_prob.shape[2], label_pred_gt_prob.shape[3]), mode='bilinear', align_corners=True)
            labeld_pred_gt_prob_3 = F.interpolate(labeld_pred_gt_prob_3, size=(label_pred_gt_prob.shape[2], label_pred_gt_prob.shape[3]), mode='bilinear', align_corners=True)
            labeld_pred_gt_prob_4 = F.interpolate(labeld_pred_gt_prob_4, size=(label_pred_gt_prob.shape[2], label_pred_gt_prob.shape[3]), mode='bilinear', align_corners=True)
            labeld_pred_gt_prob_5 = F.interpolate(labeld_pred_gt_prob_5, size=(label_pred_gt_prob.shape[2], label_pred_gt_prob.shape[3]), mode='bilinear', align_corners=True)
            unlabeled_pred_gt_prob = out_prob[option.labeled_bs:]
            unlabeled_pred_gt_prob_2 = out_prob_2[option.labeled_bs:]
            unlabeled_pred_gt_prob_3 = out_prob_3[option.labeled_bs:]
            unlabeled_pred_gt_prob_4 = out_prob_4[option.labeled_bs:]
            unlabeled_pred_gt_prob_5 = out_prob_5[option.labeled_bs:]
            unlabeled_pred_gt_prob_2_1 = F.interpolate(unlabeled_pred_gt_prob_2,
                                                       size=(ema_pred_gt_prob.shape[2], ema_pred_gt_prob.shape[3]),
                                                       mode='bilinear', align_corners=True)
            unlabeled_pred_gt_prob_3_1 = F.interpolate(unlabeled_pred_gt_prob_3,
                                                       size=(ema_pred_gt_prob.shape[2], ema_pred_gt_prob.shape[3]),
                                                       mode='bilinear', align_corners=True)
            unlabeled_pred_gt_prob_3_2 = F.interpolate(unlabeled_pred_gt_prob_3,
                                                       size=(unlabeled_pred_gt_prob_2.shape[2], unlabeled_pred_gt_prob_2.shape[3]),
                                                       mode='bilinear', align_corners=True)
            unlabeled_pred_gt_prob_4_1 = F.interpolate(unlabeled_pred_gt_prob_4,
                                                       size=(ema_pred_gt_prob.shape[2], ema_pred_gt_prob.shape[3]),
                                                       mode='bilinear', align_corners=True)
            unlabeled_pred_gt_prob_4_3 = F.interpolate(unlabeled_pred_gt_prob_4,
                                                       size=(unlabeled_pred_gt_prob_3.shape[2], unlabeled_pred_gt_prob_3.shape[3]),
                                                       mode='bilinear', align_corners=True)
            unlabeled_pred_gt_prob_4_2 = F.interpolate(unlabeled_pred_gt_prob_4,
                                                       size=(unlabeled_pred_gt_prob_2.shape[2], unlabeled_pred_gt_prob_2.shape[3]),
                                                       mode='bilinear', align_corners=True)
            unlabeled_pred_gt_prob_5_1 = F.interpolate(unlabeled_pred_gt_prob_5,
                                                       size=(ema_pred_gt_prob.shape[2], ema_pred_gt_prob.shape[3]),
                                                       mode='bilinear', align_corners=True)
            unlabeled_pred_gt_prob_5_4 = F.interpolate(unlabeled_pred_gt_prob_5,
                                                       size=(unlabeled_pred_gt_prob_4.shape[2], unlabeled_pred_gt_prob_4.shape[3]),
                                                       mode='bilinear', align_corners=True)
            unlabeled_pred_gt_prob_5_3 = F.interpolate(unlabeled_pred_gt_prob_5,
                                                       size=(unlabeled_pred_gt_prob_3.shape[2], unlabeled_pred_gt_prob_3.shape[3]),
                                                       mode='bilinear', align_corners=True)
            unlabeled_pred_gt_prob_5_2 = F.interpolate(unlabeled_pred_gt_prob_5,
                                                       size=(unlabeled_pred_gt_prob_2.shape[2], unlabeled_pred_gt_prob_2.shape[3]),
                                                       mode='bilinear', align_corners=True)
            label_feat = out_feat[:option.labeled_bs]
            unlabeled_feat = out_feat[option.labeled_bs:]

            pred1 = torch.argmax(unlabeled_pred_gt_prob, dim=1, keepdim=True).to(torch.float)  # b,1,352,352

            feat = torch.cat([label_feat, ema_feat], dim=0)

            if option.memory:
                _dequeue_and_enqueue(feat.detach(), certainty_pseudo.detach())

            # Calculate the prototypes of the foreground and background classes
            segment_queue_fg = segment_queue[1].cuda()
            segment_queue_bg = segment_queue[0].cuda()
            fg_ptr = segment_queue_ptr[1].item()
            bg_ptr = segment_queue_ptr[0].item()
            fg_is_full = segment_queue_full[1] == 1
            bg_is_full = segment_queue_full[0] == 1

            fg_valid_count = memory_size if fg_is_full else fg_ptr
            bg_valid_count = memory_size if bg_is_full else bg_ptr

            segment_queue_fg_valid = segment_queue_fg[:fg_valid_count]
            segment_queue_fg_pro = torch.mean(segment_queue_fg_valid, dim=0).unsqueeze(0).cuda()

            segment_queue_bg_valid = segment_queue_bg[:bg_valid_count]
            segment_queue_bg_pro = torch.mean(segment_queue_bg_valid, dim=0).unsqueeze(0).cuda()

            entropy_student = -torch.sum(unlabeled_pred_gt_prob * torch.log(unlabeled_pred_gt_prob + 1e-6), dim=-3,
                                         keepdim=True)

            student_threshold = max(30 * (1 - epoch / option.nEpoch), 5)

            quantile = torch.quantile(entropy_student.flatten(1),
                                      int(100 - student_threshold) / 100,
                                      dim=1)

            quantile_1 = quantile.view(entropy_student.shape[0], 1, 1, 1)
            indexes = (entropy_student > quantile_1)  # b 1 H W
            pred1[~indexes] = -1  # Pixels set to -1 do not participate in the calculation

            batch_size = pred1.shape[0]
            feat_dim = unlabeled_feat.shape[1]
            temp = 0.07
            loss_f = []
            loss_b = []
            pred1 = torch.nn.functional.interpolate(pred1, (unlabeled_feat.shape[2], unlabeled_feat.shape[3]),
                                                    mode='nearest')
            # Calculate weighted Uncertain Area Contrastive Loss
            for bs in range(batch_size):
                this_feat = unlabeled_feat[bs].contiguous().view(feat_dim, -1)  # c (h*w)
                this_label = pred1[bs].contiguous().view(-1)  # h*w
                this_label2 = pred2_d[bs].contiguous().view(-1)
                idxs = ((this_label == 1) & (this_label2 == 1)).nonzero()
                if torch.sum(idxs) != 0:
                    unlabeled_feat_fg = this_feat[:, idxs].squeeze(2)
                    unlabeled_feat_fg = unlabeled_feat_fg.permute(1, 0)
                    l_p = F.cosine_similarity(unlabeled_feat_fg,segment_queue_fg_pro, dim=-1)
                    l_p = torch.exp(l_p / temp)

                    l_f = F.cosine_similarity(unlabeled_feat_fg.unsqueeze(1), segment_queue_bg_valid.unsqueeze(0),
                                              dim=-1)
                    l_f = torch.exp(l_f / temp).sum(dim=-1)
                    loss_f.append((-torch.log(l_p / (l_p + l_f + 1e-8)).mean()).unsqueeze(0))

                idxs = ((this_label == 0) & (this_label2 == 0)).nonzero()
                if torch.sum(idxs) != 0:
                    unlabeled_feat_bg = this_feat[:, idxs].squeeze(2)
                    unlabeled_feat_bg = unlabeled_feat_bg.permute(1, 0)
                    l_p_1 = F.cosine_similarity(unlabeled_feat_bg, segment_queue_bg_pro, dim=-1)
                    l_p_1 = torch.exp(l_p_1 / temp)
                    l_f_1 = F.cosine_similarity(unlabeled_feat_bg.unsqueeze(1), segment_queue_fg_valid.unsqueeze(0),
                                                dim=-1)
                    l_f_1 = torch.exp(l_f_1 / temp).sum(dim=-1)
                    loss_b.append((-torch.log(l_p_1 / (l_p_1 + l_f_1 + 1e-8)).mean()).unsqueeze(0))
            if len(loss_f) > 0 and len(loss_b) > 0:
                loss_f = torch.cat(loss_f, dim=0).cuda()
                loss_b = torch.cat(loss_b, dim=0).cuda()
                loss_contrast = 0.7* loss_f.mean() + 0.3 * loss_b.mean()
            elif len(loss_f) > 0 and len(loss_b) == 0:
                loss_f = torch.cat(loss_f, dim=0).cuda()
                loss_contrast = loss_f.mean()
            elif len(loss_f) == 0 and len(loss_b) > 0:
                loss_b = torch.cat(loss_b, dim=0).cuda()
                loss_contrast = loss_b.mean()
            else:
                loss_contrast = 0

            # calc Sup_loss
            loss_supervised_gt = criterion(label_pred_gt_prob[:, 1, ...], gts[:option.labeled_bs])
            loss_supervised_gt_multi = (criterion(labeld_pred_gt_prob_2[:, 1, ...], gts[:option.labeled_bs]) + criterion(labeld_pred_gt_prob_3[:, 1, ...], gts[:option.labeled_bs]) + criterion(labeld_pred_gt_prob_4[:, 1, ...], gts[:option.labeled_bs]) + criterion(labeld_pred_gt_prob_5[:, 1, ...], gts[:option.labeled_bs])) #有标签的损失（监督损失）

            consistency_weight = get_current_consistency_weight(epoch + 1, option.consistency,
                                                                option.consistency_rampup)
            criterion0 = BCELoss1().cuda()

            with torch.no_grad():
                ema_gt = torch.argmax(ema_pred_gt_prob, dim=1).float()
                conf = ema_pred_gt_prob.max(dim=1)[0]
                ema_gt_5 = torch.argmax(ema_pred_gt_prob_5, dim=1).float()
                conf5 = ema_pred_gt_prob_5.max(dim=1)[0]
                ema_gt_4 = torch.argmax(ema_pred_gt_prob_4, dim=1).float()
                conf4 = ema_pred_gt_prob_4.max(dim=1)[0]
                ema_gt_3 = torch.argmax(ema_pred_gt_prob_3, dim=1).float()
                conf3 = ema_pred_gt_prob_3.max(dim=1)[0]
                ema_gt_2 = torch.argmax(ema_pred_gt_prob_2, dim=1).float()
                conf2 = ema_pred_gt_prob_2.max(dim=1)[0]

            #Multi-Scale Consistency Loss
            loss_consistency_gt = criterion0(unlabeled_pred_gt_prob[:, 1, ...], ema_gt)
            loss_consistency_gt =(loss_consistency_gt * (conf>=0.7)).sum()/(conf>=0.7).sum()
            loss_consistency_gt_5 = criterion0(unlabeled_pred_gt_prob_5[:, 1, ...], ema_gt_5)
            loss_consistency_gt_5 = (loss_consistency_gt_5 * (conf5 >= 0.7)).sum() / (conf5 >= 0.7).sum()
            loss_consistency_gt_5_1 = criterion0(unlabeled_pred_gt_prob_5_1[:, 1, ...], ema_gt)
            loss_consistency_gt_5_1 = (loss_consistency_gt_5_1 * (conf >= 0.7)).sum() / (conf >= 0.7).sum()
            loss_consistency_gt_5_2 = criterion0(unlabeled_pred_gt_prob_5_2[:, 1, ...], ema_gt_2)
            loss_consistency_gt_5_2 = (loss_consistency_gt_5_2 * (conf2 >= 0.7)).sum() / (conf2 >= 0.7).sum()
            loss_consistency_gt_5_3 = criterion0(unlabeled_pred_gt_prob_5_3[:, 1, ...], ema_gt_3)
            loss_consistency_gt_5_3 = (loss_consistency_gt_5_3 * (conf3 >= 0.7)).sum() / (conf3 >= 0.7).sum()
            loss_consistency_gt_5_4 = criterion0(unlabeled_pred_gt_prob_5_4[:, 1, ...], ema_gt_4)
            loss_consistency_gt_5_4 = (loss_consistency_gt_5_4 * (conf4 >= 0.7)).sum() / (conf4 >= 0.7).sum()
            loss_consistency_gt_5_final =loss_consistency_gt_5 + loss_consistency_gt_5_1 + loss_consistency_gt_5_2 + loss_consistency_gt_5_3 + loss_consistency_gt_5_4
            loss_consistency_gt_4 = criterion0(unlabeled_pred_gt_prob_4[:, 1, ...], ema_gt_4)
            loss_consistency_gt_4 = (loss_consistency_gt_4 * (conf4 >= 0.7)).sum() / (conf4 >= 0.7).sum()
            loss_consistency_gt_4_1 = criterion0(unlabeled_pred_gt_prob_4_1[:, 1, ...], ema_gt)
            loss_consistency_gt_4_1 = (loss_consistency_gt_4_1 * (conf >= 0.7)).sum() / (conf >= 0.7).sum()
            loss_consistency_gt_4_2 = criterion0(unlabeled_pred_gt_prob_4_2[:, 1, ...], ema_gt_2)
            loss_consistency_gt_4_2 = (loss_consistency_gt_4_2 * (conf2 >= 0.7)).sum() / (conf2 >= 0.7).sum()
            loss_consistency_gt_4_3 = criterion0(unlabeled_pred_gt_prob_4_3[:, 1, ...], ema_gt_3)
            loss_consistency_gt_4_3 = (loss_consistency_gt_4_3 * (conf3 >= 0.7)).sum() / (conf3 >= 0.7).sum()
            loss_consistency_gt_4_final = loss_consistency_gt_4 + loss_consistency_gt_4_1 + loss_consistency_gt_4_2 + loss_consistency_gt_4_3
            loss_consistency_gt_3 = criterion0(unlabeled_pred_gt_prob_3[:, 1, ...], ema_gt_3)
            loss_consistency_gt_3 = (loss_consistency_gt_3 * (conf3 >= 0.7)).sum() / (conf3 >= 0.7).sum()
            loss_consistency_gt_3_1 = criterion0(unlabeled_pred_gt_prob_3_1[:, 1, ...], ema_gt)
            loss_consistency_gt_3_1 = (loss_consistency_gt_3_1 * (conf >= 0.7)).sum() / (conf >= 0.7).sum()
            loss_consistency_gt_3_2 = criterion0(unlabeled_pred_gt_prob_3_2[:, 1, ...], ema_gt_2)
            loss_consistency_gt_3_2 = (loss_consistency_gt_3_2 * (conf2 >= 0.7)).sum() / (conf2 >= 0.7).sum()
            loss_consistency_gt_3_final = loss_consistency_gt_3 + loss_consistency_gt_3_1 + loss_consistency_gt_3_2
            loss_consistency_gt_2 = criterion0(unlabeled_pred_gt_prob_2[:, 1, ...], ema_gt_2)
            loss_consistency_gt_2 = (loss_consistency_gt_2 * (conf2 >= 0.7)).sum() / (conf2 >= 0.7).sum()
            loss_consistency_gt_2_1 = criterion0(unlabeled_pred_gt_prob_2_1[:, 1, ...], ema_gt)
            loss_consistency_gt_2_1 = (loss_consistency_gt_2_1 * (conf >= 0.7)).sum() / (conf >= 0.7).sum()
            loss_consistency_gt_2_final = loss_consistency_gt_2 + loss_consistency_gt_2_1
            loss_multi_scale_consistency_gt = (loss_consistency_gt_5_final + loss_consistency_gt_4_final + loss_consistency_gt_3_final + loss_consistency_gt_2_final)
            loss = loss_supervised_gt + loss_supervised_gt_multi + consistency_weight * (loss_consistency_gt +loss_multi_scale_consistency_gt + loss_contrast)


            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            end_batch_time = time.time_ns()
            batch_time.append((end_batch_time - start_batch_time) * 1e-9)

            update_ema_variables(model, ema_model, option.ema_decay, iter_num)
            iter_num = iter_num + 1
            progress_bar.set_postfix_str('loss: %.5s' % loss.item())

        end_epoch_time = time.time_ns()

        epoch_time.append((end_epoch_time - start_epoch_time) * 1e-9)

        scheduler.step()

        #Evaluation verification set
        metrics_result = valid_evaluate(model, valid_dataloader, val_total_batch, option.use_gpu)

        print(
            f"{'valid_evaluate':^10s}  : {', '.join([f'{k}:{v * 100:.2f}%' for k, v in metrics_result.items()])}"
        )
        performance = sum([v for k, v in metrics_result.items()])


        if (epoch + 1) % option.ckpt_period == 0:
            pth_path = os.path.join(
                option.checkpoints,
                f"{option.dataset}_{option.suffix}",
                f"{option.method}_{option.model}",
                f"exp{option.expID}",
                f"{option.labeled_perc}%",
                f"checkpoint_{epoch + 1}.pth"
            )
            torch.save(model.state_dict(), pth_path)
            print(
                f"best epoch:{best_epoch:^4d} - {', '.join([f'{k}:{v * 100:.2f}%' for k, v in best_metrics.items()])}"
            )
        if performance > best_performance:
            best_performance = performance
            best_metrics.update(metrics_result)
            best_epoch = epoch + 1

            pth_path = os.path.join(
                option.checkpoints,
                f"{option.dataset}_{option.suffix}",
                f'{option.method}_{option.model}',
                f"exp{option.expID}",
                f"{option.labeled_perc}%",
                f'checkpoint_best.pth'
            )
            torch.save(model.state_dict(), pth_path)

            print(
                f"best epoch:{best_epoch:^4d} - {', '.join([f'{k}:{v * 100:.2f}%' for k, v in best_metrics.items()])}"
            )





    log_path = os.path.join(
        option.checkpoints,
        f"{option.dataset}_{option.suffix}",
        f'{option.method}_{option.model}',
        f"exp{option.expID}",
        f"{option.labeled_perc}%",
        f'train.log'
    )

    with open(log_path, 'w') as f:
        f.write(f"best epoch:{best_epoch:>4d} - {', '.join([f'{k}:{v * 100:.2f}%' for k, v in best_metrics.items()])}")
        f.close()

    time_path = os.path.join(
        option.checkpoints,
        f"{option.dataset}_{option.suffix}",
        f'{option.method}_{option.model}',
        f"exp{option.expID}",
        f"{option.labeled_perc}%",
        f'time.log'
    )

    with open(time_path, 'w') as f:
        f.write(
            f"batch mean time:"
            f"{np.mean(batch_time):.6f}s - "
            f"{np.mean(batch_time) / 60:.6f}min - "
            f"{np.mean(batch_time) / 3600:.6f}h"
        )
        f.write('\n')

        f.write(
            f"epoch mean time:"
            f"{np.mean(epoch_time):.6f}s - "
            f"{np.mean(epoch_time) / 60:.6f}min - "
            f"{np.mean(epoch_time) / 3600:.6f}h"
        )
        f.write('\n')

        f.write(
            f"total time:"
            f"{np.sum(epoch_time) :.6f}s - "
            f"{np.sum(epoch_time) / 60:.6f}min - "
            f"{np.sum(epoch_time) / 3600:.6f}h"
        )
        f.write('\n')

        f.write(
            f"batch time(s):{', '.join([f'{t:.6f}' for t in batch_time])}"
        )
        f.write('\n')

        f.write(
            f"epoch time(s):{', '.join([f'{t:.6f}' for t in batch_time])}"
        )
        f.write('\n')

        f.write(
            f"epoch time(min):{', '.join([f'{t / 60:.6f}' for t in batch_time])}"
        )
        f.write('\n')

        f.write(
            f"epoch time(h):{', '.join([f'{t / 3600:.6f}' for t in batch_time])}"
        )
        f.write('\n')

        f.close()


if __name__ == '__main__':
    # close warning
    warnings.filterwarnings("ignore")

    print('--- EndoscopicSeg Train ---')

    for method in method_model_dict.keys():
        opt.method = method

    train(opt)

    print('Done')
