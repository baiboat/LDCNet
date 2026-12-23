import os
import torch
import torchvision.transforms.functional as tf
import random
import numpy as np

from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torch.utils.data import Dataset

import utils


from torch.utils.data import Dataset


# fix randomness on DataLoader
def is_image(src):
    return True if os.path.splitext(src)[1].lower() in [".jpg", ".png", ".tif", ".ppm"] else False


class Image2ImageLoader_zero_pad(Dataset):
    def __init__(self, x_path, y_path, mode, **kwargs):
        self.mode = mode
        self.args = kwargs["args"]
        self.image_mean = [0.485, 0.456, 0.406]
        self.image_std = [0.229, 0.224, 0.225]

        x_img_name = os.listdir(x_path)
        y_img_name = os.listdir(y_path)
        x_img_name = filter(is_image, x_img_name)
        y_img_name = filter(is_image, y_img_name)

        self.img_x_path = []
        self.img_y_path = []
        x_img_name = sorted(x_img_name)
        y_img_name = sorted(y_img_name)
        img_paths = zip(x_img_name, y_img_name)
        for item in img_paths:
            self.img_x_path.append(x_path + os.sep + item[0])
            self.img_y_path.append(y_path + os.sep + item[1])

        assert len(self.img_x_path) == len(
            self.img_y_path
        ), "Images in directory must have same file indices!!"
        print(
            f"{utils.Colors.LIGHT_RED}Mounting data on memory...{self.__class__.__name__}:{self.mode}{utils.Colors.END}"
        )

        self.img_x = []
        self.img_y = []
        for index in range(len(self.img_x_path)):
            x_path = self.img_x_path[index]
            y_path = self.img_y_path[index]
            self.img_x.append(Image.open(x_path).convert("RGB"))
            self.img_y.append(Image.open(y_path).convert("L"))

    def transform_base(self, image, target, random_gen):
        if self.mode == "validation":
            image = utils.center_padding(
                image, [int(self.args.input_size[0]), int(self.args.input_size[1])]
            )
            target = utils.center_padding(
                target, [int(self.args.input_size[0]), int(self.args.input_size[1])]
            )

        if not self.mode == "validation":
            if (random_gen.random() < 0.8) and self.args.transform_cutmix:
                rand_n = random_gen.randint(0, self.__len__() - 1)
                image_refer = Image.open(self.img_x_path[rand_n]).convert("RGB")
                target_refer = Image.open(self.img_y_path[rand_n]).convert("L")
                image, target = utils.cut_mix(image, target, image_refer, target_refer)

            if (random_gen.random() < 0.8) and self.args.transform_rand_resize:
                rand_h = (random_gen.random() * 1.5) + 0.5
                rand_w = (random_gen.random() * 1.5) + 0.5
                resize_h = int((self.args.input_size[0] * rand_h).__round__())
                resize_w = int((self.args.input_size[1] * rand_w).__round__())
                image = tf.resize(image, [resize_h, resize_w])
                target = tf.resize(
                    target, [resize_h, resize_w], interpolation=InterpolationMode.NEAREST
                )

            if hasattr(self.args, "transform_rand_crop") and self.args.transform_rand_crop:
                i, j, h, w = transforms.RandomCrop.get_params(
                    image,
                    output_size=(
                        int(self.args.transform_rand_crop),
                        int(self.args.transform_rand_crop),
                    ),
                )
                image = tf.crop(image, i, j, h, w)
                target = tf.crop(target, i, j, h, w)

            if (random_gen.random() < 0.5) and self.args.transform_hflip:
                image = tf.hflip(image)
                target = tf.hflip(target)

            if (random_gen.random() < 0.8) and self.args.transform_jitter:
                transform = transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                )
                image = transform(image)

            if (random_gen.random() < 0.5) and self.args.transform_blur:
                kernel_size = int((random.random() * 10 + 2.5).__round__())
                if kernel_size % 2 == 0:
                    kernel_size -= 1
                transform = transforms.GaussianBlur(kernel_size=kernel_size)
                image = transform(image)

            if (random_gen.random() < 0.3) and self.args.transform_perspective:
                start_p, end_p = transforms.RandomPerspective.get_params(
                    image.width, image.height, distortion_scale=0.5
                )
                image = tf.perspective(image, start_p, end_p)
                target = tf.perspective(
                    target, start_p, end_p, interpolation=InterpolationMode.NEAREST
                )

        return image, target

    def apply_rotation(self, image, target, random_gen):
        angle_min = getattr(self.args, "rotate_angle_min", -45)
        angle_max = getattr(self.args, "rotate_angle_max", 45)
        random_angle = random_gen.uniform(angle_min, angle_max)

        rotated_image = tf.rotate(
            image, angle=random_angle, interpolation=InterpolationMode.BILINEAR, fill=(0, 0, 0)
        )

        rotated_target = tf.rotate(
            target, angle=random_angle, interpolation=InterpolationMode.NEAREST, fill=0
        )

        return rotated_image, rotated_target, random_angle

    def post_process(self, image, target):
        image_tensor = tf.to_tensor(image)
        target_tensor = torch.tensor(np.array(target))

        if self.args.input_space == "GR":
            image_tensor_r = image_tensor[0].unsqueeze(0)
            image_tensor_grey = tf.to_tensor(tf.to_grayscale(image))
            image_tensor = torch.cat((image_tensor_r, image_tensor_grey), dim=0)

        if self.args.input_space == "RGB":
            image_tensor = tf.normalize(image_tensor, mean=self.image_mean, std=self.image_std)

        if self.args.n_classes <= 2:
            target_tensor[target_tensor < 128] = 0
            target_tensor[target_tensor >= 128] = 1
        target_tensor = target_tensor.unsqueeze(0)

        return image_tensor, target_tensor

    def __getitem__(self, index):
        image = self.img_x[index]
        target = self.img_y[index]
        random_gen = random.Random()

        base_image, base_target = self.transform_base(image.copy(), target.copy(), random_gen)
        base_image_tensor, base_target_tensor = self.post_process(base_image, base_target)

        rotated_image, rotated_target, rotation_angle = self.apply_rotation(
            base_image.copy(), base_target.copy(), random_gen
        )
        rotated_image_tensor, rotated_target_tensor = self.post_process(
            rotated_image, rotated_target
        )

        return (
            (base_image_tensor, self.img_x_path[index]),
            (base_target_tensor, self.img_y_path[index]),
            (rotated_image_tensor, self.img_x_path[index]),
            (rotated_target_tensor, self.img_y_path[index]),
            rotation_angle,
        )

    def __len__(self):
        return len(self.img_x_path)
