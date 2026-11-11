
import ast
import io
import logging
import os

import torch
from PIL import Image, ImageFile

from .base_dataset import BaseDataset

# fix truncated images loading
ImageFile.LOAD_TRUNCATED_IMAGES = True


class Convert:
    def __init__(self, mode='RGB'):
        self.mode = mode

    def __call__(self, image):
        return image.convert(self.mode)


class ImglistDataset(BaseDataset):
    def __init__(self,
                 name,
                 imglist_pth,
                 data_dir,
                 num_classes,
                 preprocessor,
                 data_aux_preprocessor,
                 maxlen=None,
                 dummy_read=False,
                 dummy_size=None,
                 **kwargs):
        super().__init__(**kwargs)

        self.name = name

        with open(imglist_pth) as imgfile:
            self.imglist = imgfile.readlines()

        self.data_dir = data_dir
        self.num_classes = num_classes
        self.preprocessor = preprocessor
        self.transform_image = preprocessor
        self.transform_aux_image = data_aux_preprocessor

        self.maxlen = maxlen
        self.dummy_read = dummy_read
        self.dummy_size = dummy_size

        if dummy_read and dummy_size is None:
            raise ValueError("dummy_read=True requires dummy_size")

    def __len__(self):
        if self.maxlen is None:
            return len(self.imglist)
        return min(len(self.imglist), self.maxlen)

    def getitem(self, index):
        line = self.imglist[index].strip('\n')
        tokens = line.split(' ', 1)

        image_name, extra_str = tokens[0], tokens[1]

        if self.data_dir != '' and image_name.startswith('/'):
            raise RuntimeError('image_name starts with "/"')

        path = os.path.join(self.data_dir, image_name)

        sample = dict()
        sample['image_name'] = image_name

        kwargs = {'name': self.name, 'path': path, 'tokens': tokens}

        # allow preprocessor to run setup if defined
        try:
            self.preprocessor.setup(**kwargs)
        except:
            pass

        try:
            # load image unless dummy
            if not self.dummy_read:
                with open(path, 'rb') as f:
                    content = f.read()
                buff = io.BytesIO(content)

            if self.dummy_size is not None:
                sample['data'] = torch.rand(self.dummy_size)
            else:
                image = Image.open(buff).convert('RGB')
                sample['data'] = self.transform_image(image)
                sample['data_aux'] = self.transform_aux_image(image)

            # parse extras
            extras = ast.literal_eval(extra_str)
            try:
                # e.g., {"label": 3, "something": value}
                for key, value in extras.items():
                    sample[key] = value
                sample['label'] = sample.get('label', 0)
            except AttributeError:
                # simple integer label
                sample['label'] = int(extra_str)

            # ---------- Soft Label Logic ----------
            soft_label = torch.zeros(self.num_classes)

            lbl = sample['label']

            if 0 <= lbl < self.num_classes:
                soft_label[lbl] = 1.
            else:
                # negative or out of range
                soft_label.fill_(1.0 / self.num_classes)

            sample['soft_label'] = soft_label
            # -------------------------------------

        except Exception as e:
            logging.error(f'[{path}] broken')
            raise e

        return sample

