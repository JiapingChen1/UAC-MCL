import os
from utils.transform import *
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageOps, ImageFilter
from copy import deepcopy
def blur(img, p=0.5):
    if random.random() < p:
        sigma = np.random.uniform(0.1, 2.0)
        img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
    return img



# CVC_ColonDB Dataset
class CVC_ColonDB(Dataset):
    def __init__(self, root, data2_dir, mode='train', transform=None, cache=False):
        super(CVC_ColonDB, self).__init__()
        if(mode=='train'or mode=='valid'):
            self.data_path = os.path.join(root, data2_dir)
        elif(mode=='test'):
            self.data_path = os.path.join(root, data2_dir)
        self.mode = mode
        self.id_list = []
        self.img_list = []
        self.gt_list = []

        self.images_list = os.listdir(os.path.join(self.data_path, 'images'))
        self.images_list = sorted(self.images_list)
        # self.images_list.sort(key=lambda x: int(x[:-4]))
        for img_id in self.images_list:
            self.id_list.append(img_id.split('.')[0])
            self.img_list.append(os.path.join(self.data_path, 'images', img_id))
            self.gt_list.append(os.path.join(self.data_path, 'masks', img_id))

        if transform is None:
            if mode == 'train':
                transform = transforms.Compose([
                    Resize((352, 352)),
                    RandomHorizontalFlip(),
                    RandomVerticalFlip(),
                    RandomRotation(90),
                    RandomZoom((0.9, 1.1)),
                ])
                transform1 = transforms.Compose([ToTensor()])
                self.transform1 = transform1
            elif mode == 'valid' or mode == 'test':
                transform = transforms.Compose([
                    Resize((352, 352)),
                    ToTensor(),
                ])
            self.transform = transform



        self.cache = cache
        if self.cache:
            self.cache_img = list()
            self.cache_gt = list()
            for index in range(len(self.img_list)):
                img_path = self.img_list[index]
                gt_path = self.gt_list[index]

                self.cache_img[index] = Image.open(img_path).convert('RGB')
                self.cache_gt[index] = Image.open(gt_path).convert('L')

    def __getitem__(self, index):
        if self.cache:
            img = self.cache_img[index]
            gt = self.cache_gt[index]
        else:
            img_path = self.img_list[index]
            gt_path = self.gt_list[index]

            img = Image.open(img_path).convert('RGB')
            gt = Image.open(gt_path).convert('L')

        data = {'image': img, 'label': gt}
        # gt5 = transforms.Compose([transforms.ToTensor()])(data['label']).contiguous().view(-1)
        # la = torch.unique(gt5)
        # print(la)
        if(self.mode == 'train'):
            if self.transform:
                data0 = self.transform(data) #weak augmentation
                img_1 = deepcopy(data0['image'])
                if random.random() < 0.8:
                    img_1 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_1)
                img_1 = transforms.RandomGrayscale(p=0.2)(img_1)
                img_1 = blur(img_1, p=0.5)
                img_1 = transforms.Compose([transforms.ToTensor()])(img_1)
                data0 = self.transform1(data0)
                # data0['image'] = data0['image'].type(torch.float32)
                # data0['label'] = data0['label'].type(torch.uint8)
                data0['label'] =data0['label'].round().float()





            return {'id': self.id_list[index], 'input': data0['image'], 's_input': img_1, 'label': data0['label']}
        elif self.mode == 'valid' or self.mode == 'test':
            if self.transform:
                data2 = self.transform(data) #weak augmentation
                data2['label'] = data2['label'].round().float()
            return {'id': self.id_list[index], 'image': data2['image'], 'label': data2['label']}

    def __len__(self):
        return len(self.img_list)

