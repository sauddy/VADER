import torch
import numpy as np 

class CustomCrop:
    def __init__(self, left, top, right, bottom):
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom

    def __call__(self, img):
        img = img.crop((self.left, self.top, self.right, self.bottom))
        return img

class TransformPipeline:
    def __init__(self):
        self.transforms = [
            CustomCrop(left=120, top=70, right=470, bottom=400),
            self.resize,
            self.convert_to_rgb,
            self.normalize,
            self.to_tensor
        ]

    def __call__(self, img):
        for transform in self.transforms:
            img = transform(img)
        return img

    @staticmethod
    def resize(img):
        return img.resize((256, 256))

    @staticmethod
    def convert_to_rgb(img):
        return img.convert('RGB')

    @staticmethod
    def normalize(img):
        return (np.array(img, dtype=np.float32) / 255.0)

    @staticmethod
    def to_tensor(img):
        return torch.tensor(img).permute(2, 0, 1)  # Change to CxHxW format