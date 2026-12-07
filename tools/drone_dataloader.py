import torch
import torch.utils.data
import torchvision.transforms as transforms
import numpy as np
from imageio import imread
from PIL import Image
import cv2
import os
from scipy.io import loadmat
from tqdm import tqdm

import cv2
import numpy as np
import random

import torch
from torch.nn import functional as F
from torch.utils import data

from config import config_hrnet_v2 as config


class DroneDataLoader(torch.utils.data.Dataset):
    
    def __init__(self, output_image_height=700, images=None,
                 masks=None, normalizer=None, channel_values=None):
        
        self.output_image_height    = output_image_height
        self.images                 = images
        self.masks                  = masks
        self.normalizer             = normalizer
        self.channel_values         = channel_values


        # REZA UPDATE (12/07/26)
        
        if not self.channel_values:
            self.label_dictionary = {
                            0:  {'name': 'unlabeled',   'train_id': 0,   'color': (0,   0,   0)},            
                            1:  {'name': 'paved-area',  'train_id': 1,   'color': (128, 64, 128)},
                            2:  {'name': 'dirt',        'train_id': 2,   'color': (0, 0, 128)},
                            3:  {'name': 'grass',       'train_id': 3,   'color': (0, 0, 178)},
                            4:  {'name': 'gravel',       'train_id':4,   'color': (51, 51, 51)},
                            5:  {'name': 'water',       'train_id': 5,   'color': (0, 0, 0)},
                            6:  {'name': 'rocks',       'train_id': 6,   'color': (51, 306, 51)},
                            7:  {'name': 'pool',        'train_id': 7,   'color': (102, 102, 102)},
                            8:  {'name': 'vegetation',  'train_id': 8,   'color': (10, 0, 255)},
                            9:  {'name': 'roof',        'train_id': 9,   'color': (255, 178, 102)},
                            10: {'name': 'wall',        'train_id': 10,  'color':  (153, 255, 255)},
                            11: {'name': 'window',      'train_id': 11,  'color': (0, 255, 255)},
                            12: {'name': 'door',        'train_id': 12,  'color': (255, 153, 153)},
                            13: {'name': 'fence',       'train_id': 13,  'color': (255, 0, 0)},
                            14: {'name': 'fence-pole',  'train_id': 14,  'color': (178, 178, 0)},
                            15: {'name': 'person',      'train_id': 15,  'color': (255, 102, 178)},
                            16: {'name': 'dog',         'train_id': 16,  'color': (153, 204, 255)},
                            17: {'name': 'car',         'train_id': 17,  'color': (255, 153, 178)},
                            18: {'name': 'bicycle',     'train_id': 18,  'color': (229, 0, 0)},
                            19: {'name': 'tree',        'train_id': 19,  'color': (0, 153, 0)},
                            20: {'name': 'bald-tree',   'train_id': 20,  'color': (0, 229, 77)},
                            21: {'name': 'ar-marker',   'train_id': 21,  'color': (242, 243, 245)},
                            22: {'name': 'obstacle',    'train_id': 22,  'color': (0, 0, 77)},
                            23: {'name': 'conflicting', 'train_id': 23,  'color': (0, 178, 0)},                            
                        }
        else:
            self.label_dictionary = self.channel_values

        self.length = len(self.images)
        
        #import pdb
        print(f"DroneDataLoader: total images: {len(self.images)}")
        print(f"DroneDataLoader: total masks: {len(self.masks)}")
        print(f"DroneDataLoader: labels: {self.label_dictionary}")
        print(f"DroneDataLoader: transform: {self.normalizer}")

        if self.length == 0:
            raise FileNotFoundError('No dataset files found')

    @staticmethod
    def numpy_to_torch(s):
        if len(s.shape) == 2:
            return torch.from_numpy(np.expand_dims(s, 0).astype(np.float32))
        else:
            return torch.from_numpy(s.astype(np.float32))

    def get_label_dict(self):
        return self.label_dictionary

    def get_image_nd_label(self, index):
        
        image = self.images[index]
        label = self.masks[index]
        
        # print(np.unique(label))
        # img_h, img_w = image.shape[0], image.shape[1]
        # ratio = img_w / img_h
        # out_width = int(ratio * self.output_image_height)
        # output_size= (self.output_image_height, out_width)
        # output_size = (self.output_image_height, self.output_image_height)
        # if (image.shape[0], image.shape[1]) != output_size:
        #     image = cv2.resize(image, output_size, 0, 0, interpolation=cv2.INTER_LINEAR)
        # if (label.shape[0], label.shape[1]) != output_size:
        #     label = cv2.resize(label, output_size, 0, 0, interpolation=cv2.INTER_NEAREST)
        # print(image.shape, label.shape)
        # print(np.unique(label))
        
        return image, label

    def __getitem__(self, index):        
        img, label_image_gray = self.get_image_nd_label(index)

        if self.normalizer:
            #import pdb
            #pdb.set_trace()
            image, label_image_gray = self.normalizer(img, label_image_gray)
        else:
            raise NotImplementedError("Normalizer not implemented...")

        return image, label_image_gray

    def __len__(self):
        return len(self.images)
