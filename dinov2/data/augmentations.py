import logging
import random
from torchvision import transforms
from .transforms import GaussianBlur, make_normalize_transform

logger = logging.getLogger("dinov2")

class DataAugmentationDINO(object):
    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number,
        global_crops_size=224,
        local_crops_size=96,
        solarize=False,
        use_ect=False,
        ect_source_size=392,
        ect_base_scale_range=(0.9, 1.1),
        ect_aspect_ratio_range=(0.95, 1.05)
    ):
        self.global_crops_scale = global_crops_scale
        self.local_crops_scale = local_crops_scale
        self.local_crops_number = local_crops_number
        self.global_crops_size = global_crops_size
        self.local_crops_size = local_crops_size
        self.solarize = solarize
        self.use_ect = use_ect
        self.ect_source_size = ect_source_size
        self.ect_base_scale_range = ect_base_scale_range
        self.ect_aspect_ratio_range = ect_aspect_ratio_range

        logger.info("###################################")
        logger.info("Using data augmentation parameters:")
        logger.info(f"global_crops_scale: {global_crops_scale}")
        logger.info(f"local_crops_scale: {local_crops_scale}")
        logger.info(f"local_crops_number: {local_crops_number}")
        logger.info(f"global_crops_size: {global_crops_size}")
        logger.info(f"local_crops_size: {local_crops_size}")
        logger.info(f"use_ect: {use_ect}")
        logger.info(f"ect_source_size: {ect_source_size}")
        logger.info(f"ect_base_scale_range: {ect_base_scale_range}")
        logger.info(f"ect_aspect_ratio_range: {ect_aspect_ratio_range}")
        logger.info("###################################")

        # Define geometric augmentations
        if self.use_ect:
            self.geometric_augmentation_global = transforms.Compose(
                [
                    ECT(self.ect_source_size, self.global_crops_size, self.ect_base_scale_range, self.ect_aspect_ratio_range),
                    transforms.RandomHorizontalFlip(p=0.5),
                ]
            )

            self.geometric_augmentation_local = transforms.Compose(
                [
                    ECT(self.ect_source_size, self.local_crops_size, self.ect_base_scale_range, self.ect_aspect_ratio_range),
                    transforms.RandomHorizontalFlip(p=0.5),
                ]
            )
        else:
            self.geometric_augmentation_global = transforms.Compose(
                [
                    transforms.RandomResizedCrop(
                        global_crops_size, scale=global_crops_scale, interpolation=transforms.InterpolationMode.BICUBIC
                    ),
                    transforms.RandomHorizontalFlip(p=0.5),
                ]
            )

            self.geometric_augmentation_local = transforms.Compose(
                [
                    transforms.RandomResizedCrop(
                        local_crops_size, scale=local_crops_scale, interpolation=transforms.InterpolationMode.BICUBIC
                    ),
                    transforms.RandomHorizontalFlip(p=0.5),
                ]
            )

        # Color distortions / blurring
        color_jittering = transforms.Compose(
            [
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                    p=0.8,
                ),
                transforms.RandomGrayscale(p=0.2),
            ]
        )

        global_transfo1_extra = GaussianBlur(p=1.0)

        global_transfo2_extra = [GaussianBlur(p=0.1)]
        if self.solarize:
            global_transfo2_extra.append(transforms.RandomSolarize(threshold=128, p=0.2))

        global_transfo2_extra = transforms.Compose(global_transfo2_extra)

        local_transfo_extra = GaussianBlur(p=0.5)

        # Normalization
        self.normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                make_normalize_transform(),
            ]
        )

        self.global_transfo1 = transforms.Compose([color_jittering, global_transfo1_extra, self.normalize])
        self.global_transfo2 = transforms.Compose([color_jittering, global_transfo2_extra, self.normalize])
        self.local_transfo = transforms.Compose([color_jittering, local_transfo_extra, self.normalize])

    def __call__(self, image):
        output = {}

        # Global crops:
        im1_base = self.geometric_augmentation_global(image)
        global_crop_1 = self.global_transfo1(im1_base)

        im2_base = self.geometric_augmentation_global(image)
        global_crop_2 = self.global_transfo2(im2_base)

        output["global_crops"] = [global_crop_1, global_crop_2]

        # Global crops for teacher:
        output["global_crops_teacher"] = [global_crop_1, global_crop_2]

        # Local crops:
        local_crops = [
            self.local_transfo(self.geometric_augmentation_local(image)) for _ in range(self.local_crops_number)
        ]
        output["local_crops"] = local_crops
        output["offsets"] = ()

        return output

class ECT(object):
    def __init__(self, source_size, target_size, base_scale_range, aspect_ratio_range):
        self.source_size = source_size
        self.target_size = target_size
        self.base_scale_range = base_scale_range
        self.aspect_ratio_range = aspect_ratio_range

    def __call__(self, image):
        # Randomly select a scale and aspect ratio within the specified ranges
        scale = random.uniform(*self.base_scale_range)
        aspect_ratio = random.uniform(*self.aspect_ratio_range)

        # Calculate the size of the crop
        crop_height = int(self.source_size * scale * aspect_ratio)
        crop_width = int(self.source_size * scale / aspect_ratio)

        # Ensure the crop size does not exceed the source size
        crop_height = min(crop_height, self.source_size)
        crop_width = min(crop_width, self.source_size)

        # Randomly select a position for the crop
        top = random.randint(0, self.source_size - crop_height)
        left = random.randint(0, self.source_size - crop_width)

        # Crop the image
        cropped_image = transforms.functional.crop(image, top, left, crop_height, crop_width)

        # Resize the cropped image to the target size
        resized_image = transforms.functional.resize(cropped_image, self.target_size, interpolation=transforms.InterpolationMode.BICUBIC)

        return resized_image