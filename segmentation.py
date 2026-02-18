import gc
import os
import shutil
import zipfile
import pandas as pd
import warnings
from glob import glob
from dataclasses import dataclass

import cv2
import requests
import numpy as np
from torchmetrics.functional.segmentation import mean_iou
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.cuda import amp
from torch.optim import Adam
import torch.nn.functional as F
from torch.utils.data import Dataset,Subset
from torch.utils.data import DataLoader

from torchmetrics import MeanMetric
from torchmetrics.classification import MulticlassAccuracy

from torchinfo import summary
from torchvision import models
import torchvision.transforms.functional as TF
from torchvision.models.feature_extraction import create_feature_extractor

import albumentations as A
from albumentations.pytorch import ToTensorV2

import warnings
warnings.filterwarnings("ignore",category=UserWarning)

from sklearn.model_selection import train_test_split
##############
import helper_functions as hf

#DatasetClass

class SemSegDataset(Dataset):
    def __init__(self,*,data_path,images_folder='imgs/imgs',masks_folder='masks/masks',image_size=(384,384),csv_name='train.csv',is_train=False,transforms=None):
        super().__init__()
        self.image_size = image_size
        self.images_path = os.path.join(data_path,images_folder)
        self.masks_path = os.path.join(data_path,masks_folder)

        csv_path =os.path.join(data_path,csv_name)
        df =pd.read_csv(csv_path)
        files_ids = df["ImageID"].astype(str).tolist()

        self.images_ids = [f"{i}.jpg" for i in files_ids]
        self.is_train = is_train

        self.transforms = transforms

    def __len__(self):
        return len(self.images_ids)

    def load_file(self,file_path,interpolation=cv2.INTER_NEAREST):
        if not os.path.exists(file_path):
            return None

        file = cv2.imread(file_path,cv2.IMREAD_COLOR)[:,:,::-1]
        file = cv2.resize(file,self.image_size,interpolation=interpolation)

        return file

    def __getitem__(self, idx):
        image_name=self.images_ids[idx]

        img_path = os.path.join(self.images_path,image_name)

        mask_name=os.path.splitext(image_name)[0]+".png"
        mask_path= os.path.join(self.masks_path,mask_name)

        image=self.load_file(img_path,interpolation=cv2.INTER_CUBIC)

        if os.path.exists(mask_path):
            mask = self.load_file(mask_path,interpolation=cv2.INTER_NEAREST)
            mask = mask[...,0]

            transformed = self.transforms(image=image,mask = mask)
            image,mask = transformed['image'],transformed['mask'].to(torch.long)

            return image,mask
        else:
            transformed = self.transforms(image = image)
            image = transformed['image']
            mask = None
            return image,mask

#get dataset from train.csv and split into train and validate subdataset.


# def denormalize(tensors,mean=(0.284,0.456,0.406),std = (0.229,0.224,0.225)):
#     for c in range(3):
#         tensors[:,c,:,:].mul_(std[c]).add_(mean[c])
#
#     return torch.clamp(tensors,min=0.0,max=1.0)
#
# def num_to_rgb(num_arr, color_map=id2color):
#     single_layer = np.squeeze(num_arr)
#     output = np.zeros(num_arr.shape[:2] + (3,))
#
#     for k in color_map.keys():
#         output[single_layer == k] = color_map[k]
#
#     return np.float32(output) / 255.0 # return a floating point array in range [0.0, 1.0]
# def image_overlay(image,segmented_image):
#     alpha = 1.0  # Transparency for the original image.
#     beta = 0.7  # Transparency for the segmentation map.
#     gamma = 0.0  # Scalar added to each sum.
#
#     segmented_image = cv2.cvtColor(segmented_image, cv2.COLOR_RGB2BGR)
#
#     image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
#
#     image = cv2.addWeighted(image, alpha, segmented_image, beta, gamma, image)
#     image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#
#     return np.clip(image, 0.0, 1.0)
#
# def display_image_and_mask(*,images,masks,color_mask=False,color_map = id2color):
#     title = ['GT Image', 'GT Mask', 'Overlayed Mask']
#
#     for idx in range(images.shape[0]):
#
#         image = images[idx]
#         grayscale_gt_mask = masks[idx]
#
#         plt.figure(figsize=(12, 4))
#
#         # Create RGB segmentation map from grayscale segmentation map.
#         rgb_gt_mask = num_to_rgb(grayscale_gt_mask, color_map=color_map)
#
#         # Create the overlayed image.
#         overlayed_image = image_overlay(image, rgb_gt_mask)
#
#         # Plot image, segmentation map and overlayed image.
#         plt.subplot(1, 3, 1)
#         plt.title(title[0])
#         plt.imshow(image)
#         plt.axis('off')
#
#         plt.subplot(1, 3, 2)
#         plt.title(title[1])
#         if color_mask:
#             plt.imshow(rgb_gt_mask)
#         else:
#             plt.imshow(grayscale_gt_mask)
#         plt.axis('off')
#
#         plt.subplot(1, 3, 3)
#         plt.title(title[2])
#         plt.imshow(overlayed_image)
#         plt.axis('off')
#
#         plt.show()
#         plt.close()
#     return
#
#
# for batch_images,batch_masks in valid_loader:
#     batch_images = denormalize(batch_images).permute(0, 2, 3, 1).numpy()
#     batch_masks  = batch_masks.numpy()
#
#     display_image_and_mask(images=batch_images, masks=batch_masks, color_mask=True)
#
#     break
id2color={
    0: (0, 0, 0),  # Background - Black
    1: (175, 100, 100),  # Person - Brownish pink
    2: (0, 128, 0),  # Bike - Green
    3: (128, 128, 128),  # Car - Gray
    4: (128, 0, 0),  # Drone - Dark Red
    5: (0, 0, 128),  # Boat - Navy Blue
    6: (255, 0, 255),  # Animal - Magenta
    7: (255, 0, 0),  # Obstacle - Bright Red
    8: (204, 136, 0),  # Construction - Brownish Orange
    9: (0, 64, 0),  # Vegetation - Dark Green
    10: (128, 128, 0),  # Road - Olive
    11: (0, 128, 128),  # Sky - Teal
}
rev_id2color = {value:key for key,value in id2color.items()}
def rgb_to_grayscale(rgb_arr,color_map=rev_id2color):
    reshaped_rgb_arr = rgb_arr.reshape((-1,3))

    unique_pixels,inverse = np.unique(reshaped_rgb_arr,axis=0,return_inverse=True)

    grayscale_map = np.array([color_map.get(tuple(pixel),0) for pixel in unique_pixels])[inverse]

    return grayscale_map.reshape(rgb_arr.shape[:2])

def num_to_rgb(num_arr,color_map=id2color):
    single_layer = np.squeeze((num_arr))
    output = np.zeros(num_arr.shape[:2]+(3,))

    for k in color_map.keys():
        output[single_layer==k] = color_map[k]

    return np.float32(output)/255.0  # return a floating point array in range [0.0, 1.0]
def denormalize(tensor,mean =(0.485,0.456,0.406), std=(0.229,0.224,0.225)):
    for c in range(3):
        tensor[c]=tensor[c]*std[c]+mean[c]
    return torch.clamp(tensor,0,1)

def visualization(dataset,num_samples=5,color_map=id2color):

    plt.figure(figsize=(12,num_samples*3))
    indices = np.random.choice(len(dataset),num_samples,replace=False)
    for i,index in enumerate(indices):
        image,mask = dataset[index]
        image = denormalize(image).permute(1,2,0).numpy()#(C,H,W)->(H,W,C)
        # if mask.shape[2]!=1:
        #     mask = mask[...,0]
        rgb_gt_mask = num_to_rgb(mask, color_map=color_map)
        mask = mask.numpy()
        plt.subplot(num_samples,2,2*i+1)
        plt.imshow(image)
        plt.title(f"Image{index}")
        plt.axis("off")

        plt.subplot(num_samples,2,2*i+2)
        plt.imshow(mask)
        plt.title(f"Mask{index}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()
    plt.close()



def dice_coofficient(pred,target,num_classes=12,eps=1e-6):
    dices = []
    device = pred.device

    for c in range(num_classes):
        pred_c = (pred==c).float()
        target_c = (target==c).float()

        intersection =(pred_c*target_c).sum()
        pred_sum = pred_c.sum()
        target_sum = target_c.sum()

        if pred_sum + target_sum ==0:
            dice=torch.tensor(1.0,device=device)


        else:
            dice = (2*intersection+eps)/(pred_sum + target_sum+eps)

        dices.append(dice)

    return torch.stack(dices).mean()

def create_resnet_backbone(resnet_backbone_name="resnet50", output_stride=32):

    assert output_stride in (8, 16, 32), "The accepted values for the 'output_stide' parameter is one of (8, 16, 32)"

    # For output_stride = 8 , Input: 256, Output: 32, 256/32 = 8
    # For output_stride = 16, Input: 256, Output: 16, 256/16 = 16
    # For output_stride = 32, Input: 256, Output: 8,  256/8  = 32

    # Depending on the output stride requested the dilation_rate, padding and strides of
    # layer2, layer3 and layer4 are changed.

    # For output_stride = 8, properties of blocks layer3, layer4 are changed.
    # For output_stride = 16, properties of block layer4 are changed.

    # key: ((apply_dilation), (upscale_layer --> perform upscaling for that layer in U-Net decoder))
    # The 3 values in "apply_dilation" tuple corresponds to (layer2, layer3, layer4)
    # The 4 values in "upscale_layer" tuple correspond to whether upscaling should be applied
    # to (layer1, layer2, layer3, layer4)

    OS2layer_mapping = {
        8: ((False, True, True), (True, True, False, False)),
        16: ((False, False, True), (True, True, True, False)),
        32: ((False, False, False), (True, True, True, True)),
    }

    dilated_layers, upscale_layers = OS2layer_mapping[output_stride]

    if resnet_backbone_name in ("resnet18", "resnet34") and output_stride != 32:
        print("Dilated ResNet18 and ResNet34 not available. Defaulting to regular convolutions.")

        dilated_layers, upscale_layers = OS2layer_mapping[32]

    _bck = getattr(models, resnet_backbone_name)(weights=None, replace_stride_with_dilation=dilated_layers)

    return_nodes = {
        "relu": "out_1",
        "layer1": "out_2",
        "layer2": "out_3",
        "layer3": "out_4",
        "layer4": "out_5",
    }

    # Encoder
    encoder = create_feature_extractor(_bck, return_nodes=return_nodes)

    # Dry run to get number of channels.
    with torch.no_grad(): temp_out = encoder(torch.randn(2, 3, 384, 384))
    per_level_channels_dict = {f"{k}": v.shape[1] for k, v in temp_out.items()}

    return encoder, upscale_layers, per_level_channels_dict

class DoubleConv(nn.Module):
    def __init__(self,in_channels = 64,out_channels = 64):
        super().__init__()

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels,out_channels,kernel_size=3,padding=1,bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Conv2d(out_channels,out_channels,kernel_size=3,padding=1,bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True)
        )
    def forward(self,x):
        return self.double_conv(x)

class Concat(nn.Module):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)

    def forward(self,first,second):
        out = torch.cat((first,second),dim=1)
        return out

class DecoderBlock(nn.Module):
    def __init__(self, in_channels=2048, out_channels=512, upscale_layer=True):
        super().__init__()

        if upscale_layer:
            self.decode = nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=2,
                stride=2
            )
        else:
            self.decode = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1
            )

        # 2️⃣ 拼接与卷积混合
        self.concat = Concat()
        self.mixer = DoubleConv(in_channels=out_channels * 2, out_channels=out_channels)

    def forward(self, decoder_in, encoder_in):
        decoder_in = self.decode(decoder_in)

        # 拼接 encoder 和 decoder 的特征
        out = self.concat(decoder_in, encoder_in)
        # 通过 DoubleConv 进一步融合
        out = self.mixer(out)

        return out

def create_classifier(in_channels=32,out_channels=4):
    classifier = nn.Sequential(
        nn.ConvTranspose2d(in_channels=in_channels,out_channels=in_channels,kernel_size=2,stride=2),
        nn.Conv2d(in_channels=in_channels,out_channels = in_channels,kernel_size=3,stride=1,padding="same"),
        nn.BatchNorm2d(in_channels),
        nn.ReLU(),
        nn.Conv2d(in_channels=in_channels,out_channels=out_channels,kernel_size=1,bias=False),
    )
    return classifier

class UNet(nn.Module):
    def __init__(self,num_classes = 12,resnet_backbone_name="resnet50",output_stride=8):
        super().__init__()
        self.encoder,upscale_layers,channels_dict=create_resnet_backbone(
            resnet_backbone_name=resnet_backbone_name,
            output_stride=output_stride,
        )

        # Number of Channels from each encoder level.
        out_1_ch = channels_dict["out_1"]
        out_2_ch = channels_dict["out_2"]
        out_3_ch = channels_dict["out_3"]
        out_4_ch = channels_dict["out_4"]
        out_5_ch = channels_dict["out_5"]

        # Decoder Block 1
        self.dec_1 = DecoderBlock(in_channels=out_5_ch, out_channels=out_4_ch, upscale_layer=upscale_layers[-1])

        # Decoder Block 2
        self.dec_2 = DecoderBlock(in_channels=out_4_ch, out_channels=out_3_ch, upscale_layer=upscale_layers[-2])

       # Decoder Block 3
        self.dec_3 = DecoderBlock(in_channels=out_3_ch, out_channels=out_2_ch, upscale_layer=upscale_layers[-3])

        # Decoder Block 4
        self.dec_4 = DecoderBlock(in_channels=out_2_ch, out_channels=out_1_ch, upscale_layer=upscale_layers[-4])

        self.classifier = create_classifier(out_1_ch,num_classes)
    def forward(self,x):
        encoder_outs = self.encoder(x)

        out = self.dec_1(encoder_outs["out_5"], encoder_outs["out_4"])

        out = self.dec_2(out, encoder_outs["out_3"])

        out = self.dec_3(out, encoder_outs["out_2"])

        out = self.dec_4(out, encoder_outs["out_1"])

        out = self.classifier(out)

        return out

def train(model,dataloader,optimizer,criterion,device="cpu",epoch_idx =1, total_epochs = 20):
    model.train()

    loss_record = MeanMetric()
    dice_record = MeanMetric()

    with tqdm(total = len(dataloader),ncols=122) as tq:
        tq.set_description(f"Train:: Epoch {epoch_idx}/{total_epochs}")

        for images, masks in dataloader:
            images,masks = images.to(device),masks.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda',enabled=(device == "cuda")):
                logits=model(images)
                loss = criterion(logits,masks)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            dice = dice_coofficient(preds, masks)
            total_loss = loss + (1 - dice) * 0.5

            total_loss.backward()
            optimizer.step()


            loss_record.update(total_loss.item())
            dice_record.update(dice.item())

            tq.set_postfix(loss=loss_record.compute().item(), dice=dice_record.compute().item())
            tq.update(1)
    tq.close()
    return loss_record.compute().item(),dice_record.compute().item()

def iou_per_class(pred,target,num_classes=12):
    ious=[]
    for c in range(num_classes):
        pred_c = (pred==c)
        target_c = (target==c)
        intersection =(pred_c &target_c).sum().float()
        union = (pred_c|target_c).sum().float()
        if union==0:
            iou = torch.tensor(1.0,device=pred.device)
        else:
            iou = intersection/union
        ious.append(iou)
    return torch.stack(ious),torch.mean(torch.stack(ious))

@torch.no_grad
def validate(model,dataloader,criterion,device="cpu",epoch_idx=1,total_epochs = 20,num_classes=12):
    model.eval()
    loss_record = MeanMetric().to(device)
    dice_record = MeanMetric().to(device)
    iou_sums = torch.zeros(num_classes,device = device)
    iou_counts=0

    with tqdm(total=len(dataloader), ncols=122) as tq:
        tq.set_description(f"Valid:: Epoch {epoch_idx}/{total_epochs}")

        for images, masks in dataloader:
            images, masks = images.to(device), masks.to(device)
            with torch.amp.autocast(device_type='cuda', enabled=(device == "cuda")):
                logits = model(images)
                loss = criterion(logits, masks)
            probs = torch.softmax(logits,dim=1)
            preds = torch.argmax(logits, dim=1)
            dice = dice_coofficient(preds, masks)

            ious,mean_iou = iou_per_class(preds,masks,num_classes)
            iou_sums+=ious
            iou_counts+=1

            loss_record.update(loss.item())
            dice_record.update(dice.item())

            tq.set_postfix(loss=loss_record.compute().item(), dice=dice_record.compute().item())
            tq.update(1)
    tq.close()
    mean_iou_per_class = iou_sums/iou_counts
    mean_iou = mean_iou_per_class.mean().item()
    return loss_record.compute().item(), dice_record.compute().item(),mean_iou_per_class.detach().cpu().numpy(),mean_iou

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_path = "best_model.pth"

    model = UNet(num_classes=12, resnet_backbone_name="resnet50").to(device)
    optimizer = Adam(model.parameters(), lr=1e-4)
#    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=0.5,patience=3)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

    num_epochs = 100
    best_dice = 0.0
    train_losses, val_losses = [], []
    val_iou_per_class_list = []
    val_mean_iou_list = []

    for epoch in range(1, num_epochs + 1):
        train_loss, train_dice = train(model, train_loader, optimizer, criterion, device, epoch, num_epochs)
        val_loss, val_dice, val_iou_per_class, val_mean_iou = validate(model, valid_loader, criterion, device, epoch,
                                                                       num_epochs)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_iou_per_class_list.append(val_iou_per_class)  # shape (12,)
        val_mean_iou_list.append(val_mean_iou)  # float

        if val_dice > best_dice:
            best_dice = val_dice
            print("Model Improved. Saving...", end="")
            print(f"Best dice is {best_dice}")
            checkpoint_dict = {
                "optimizer": optimizer.state_dict(),
                "model": model.state_dict(),
            }
            torch.save(checkpoint_dict, save_path)
            del checkpoint_dict
            print("Done.\n")

        scheduler.step(val_dice)
        print(f"Epoch [{epoch}/{num_epochs}] → TrainLoss: {train_loss:.4f}, ValLoss: {val_loss:.4f}, "
              f"TrainDice: {train_dice:.4f}, ValDice: {val_dice:.4f},Best Dice:{val_dice:.4f}")

    # ----------------------------
    # draw
    # ----------------------------
    # plt.figure(figsize=(10, 6))
    #
    # # loss
    # plt.subplot(2, 1, 1)
    # plt.plot(train_losses, label='Train Loss', marker='o')
    # plt.plot(val_losses, label='Validation Loss', marker='o')
    # plt.xlabel('Epoch')
    # plt.ylabel('Loss')
    # plt.title('Training & Validation Loss')
    # plt.legend()
    # plt.grid(True)
    #
    # # IOU
    # plt.subplot(2, 1, 2)
    # for i in range(12):
    #     plt.plot([v[i] for v in val_iou_per_class_list], label=f'Class {i} IoU')
    # plt.plot(val_mean_iou_list, label='Mean IoU', color='black', linewidth=2, marker='o')
    # plt.xlabel('Epoch')
    # plt.ylabel('IoU')
    # plt.title('Validation IoU per Class and Mean IoU')
    # plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    # plt.grid(True)
    #
    #
    # plt.tight_layout()
    # plt.show()
    ###new draw :
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    # 左图 - Train Loss
    axs[0].plot(train_losses, color='blue', marker='o', label='Train Loss')
    axs[0].set_title('Train Loss per Epoch')
    axs[0].set_xlabel('Epoch')
    axs[0].set_ylabel('Loss')
    axs[0].grid(True)
    axs[0].legend()

    # 右图 - Validation Loss
    axs[1].plot(val_losses, color='red', marker='o', label='Validation Loss')
    axs[1].set_title('Validation Loss per Epoch')
    axs[1].set_xlabel('Epoch')
    axs[1].set_ylabel('Loss')
    axs[1].grid(True)
    axs[1].legend()

    plt.tight_layout()
    plt.show()

    # ==================================
    # 2️⃣ IoU for all classes + mean IoU
    # ==================================
    num_classes = 12
    fig, axs = plt.subplots(4, 3, figsize=(15, 12))
    axs = axs.flatten()

    for i in range(num_classes):
        axs[i].plot([v[i] for v in val_iou_per_class_list], marker='o', label=f'Class {i} IoU')
        axs[i].set_title(f'Class {i} IoU')
        axs[i].set_xlabel('Epoch')
        axs[i].set_ylabel('IoU')
        axs[i].grid(True)
        axs[i].legend()

    # 最后一张画 Mean IoU
    axs[-1].plot(val_mean_iou_list, color='black', marker='o', label='Mean IoU')
    axs[-1].set_title('Mean IoU (All Classes)')
    axs[-1].set_xlabel('Epoch')
    axs[-1].set_ylabel('IoU')
    axs[-1].grid(True)
    axs[-1].legend()

    # 如果最后有空余子图（比如 13 个不满 4x3），隐藏掉
    for j in range(len(axs)):
        if j > num_classes:  # 12 classes + mean IoU = 13 图
            axs[j].axis('off')

    plt.tight_layout()
    plt.show()

def inference_visualize(model,dataset,device="cpu",num_samples=3):
    model.eval()
    plt.figure(figsize=(12,num_samples*3))
    indices = np.random.choice(len(dataset),num_samples,replace=False)
    for i, idx in enumerate(indices):
        image, mask = dataset[idx]
        image = image.unsqueeze(0).to(device)
        pred = torch.argmax(model(image), dim=1).squeeze(0).cpu().numpy()
        image = image.squeeze(0).cpu()
        image = denormalize(image).permute(1, 2, 0).numpy()
        mask = mask.numpy()

        rgb_pred = num_to_rgb(pred)
        rgb_gt = num_to_rgb(mask)

        plt.subplot(num_samples, 3, 3 * i + 1)
        plt.imshow(image);
        plt.axis("off");
        plt.title("Input")

        plt.subplot(num_samples, 3, 3 * i + 2)
        plt.imshow(rgb_gt);
        plt.axis("off");
        plt.title("Ground Truth")

        plt.subplot(num_samples, 3, 3 * i + 3)
        plt.imshow(rgb_pred);
        plt.axis("off");
        plt.title("Prediction")

    plt.tight_layout()
    plt.show()
    # Usage:
#    inference_visualize(model, dataset=dataset, device=device, num_samples=5)

# Usage:
# generate_submission(model, "data/test/", output_csv="submission.csv", device=device)
def rle_encode(mask):
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0],pixels,[0]])
    runs = np.where(pixels[1:]!=pixels[:-1])[0]+1
    runs[1::2]-=runs[::2]
    return ' '.join(str(x) for x in runs)

def generate_submission(data_path="opencv-pytorch-segmentation-project-round2",
                        model_path="best_model.pth",
                        output_csv="submission.csv"):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    #define and load the model
    best_model = UNet(num_classes=12, resnet_backbone_name="resnet50").to(device)
    state_dict = torch.load("best_model.pth", map_location=device)
    best_model.load_state_dict(state_dict["model"])
    best_model.eval()

    transform = A.Compose([
        A.Resize(384, 384),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    test_df = pd.read_csv(os.path.join(data_path,"test.csv"))
    img_ids=test_df["ImageID"].astype(str).tolist()
    img_dir=os.path.join(data_path,"imgs","imgs")

    submission_data=[]

    with torch.no_grad():
        for img_id in img_ids:
            img_filename=f"{img_id}.jpg"
            img_path=os.path.join(img_dir,img_filename)
            if not os.path.exists(img_path):
                print("File not exists")
                continue
            image=cv2.imread(img_path)[:,:,::-1]
            orig_h, orig_w = image.shape[:2]

            image=transform(image=image)["image"].unsqueeze(0).to(device)
            logits=best_model(image)
            preds=torch.argmax(F.softmax(logits,dim=1),dim=1)
            preds = F.interpolate(preds.unsqueeze(1).float(),
                                      size=(orig_h, orig_w),
                                      mode='nearest').squeeze(1).long()  # [1, H, W]

            preds=preds.squeeze(0).cpu().numpy().astype(np.uint8)

            for class_id in range(12):
                class_mask = (preds == class_id).astype(np.uint8)
                rle = rle_encode(class_mask)

                submission_data.append({
                    "ImageID": f"{img_id}_{class_id}",
                    "EncodedPixels":rle
                })

    sub_df=pd.DataFrame(submission_data,columns=["ImageID", "EncodedPixels"])
    sub_df.to_csv(output_csv,index=False)

    return
if __name__=="__main__":
    data_path = "opencv-pytorch-segmentation-project-round2"
    data_path = os.path.join(os.getcwd(), data_path)

    train_transforms = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(translate_percent=0.0625, scale=(0.9, 1.1), rotate=(-45, 45), p=0.5),
        A.Resize(384, 384),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    val_test_transforms = A.Compose([
        A.Resize(384, 384),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    dataset = SemSegDataset(
        data_path=data_path,
        csv_name='train.csv',
        images_folder='imgs/imgs',
        masks_folder='masks/masks',
        transforms=None
    )

    indices = list(range(len(dataset)))

    train_idx, valid_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=42)

    train_dataset = Subset(dataset, train_idx)
    train_dataset.dataset.transforms = train_transforms

    valid_dataset = Subset(dataset, valid_idx)
    valid_dataset.dataset.transforms = val_test_transforms
    print(f"The size of train is {len(train_dataset)} \n")
    print(f"The size of validate is {len(valid_dataset)}\n")

    visualization(dataset=dataset, num_samples=5)

    main()
    generate_submission()
    '''    
    output_csv = "submission.csv"

    best_model.eval()
    best_model.to(device)


    # read test.vsv
    test_df = pd.read_csv(test_csv)
    img_ids = test_df["ID"].tolist()

    # 读取 sample_submission 只为了获取正确的列名
    sample_df = pd.read_csv(sample_submission_csv)
    expected_columns = sample_df.columns.tolist()

    test_transform = val_test_transforms(img_size=img_size, mean=mean, std=std)

    predictions = []

    with torch.no_grad():
        for img_id in img_ids:
            img_path = os.path.join(test_img_root,img_id)

            image = Image.open(img_path).convert("RGB")
            image = test_transform(image).unsqueeze(0).to(device)
            output = best_model(image)
            pred_idx = torch.argmax(F.softmax(output,dim =1),dim=1).item()

            predictions.append(class_names[pred_idx])


    # === 关键：生成与 sample_submission.csv 相同格式的 DataFrame ===
    submission = pd.DataFrame({
        "ID": img_ids,
        "CLASS": predictions
    })

    # 保证列顺序和 sample_submission 一样
    submission = submission[expected_columns]

    # 保存
    submission.to_csv(output_csv, index=False)
    print(f"✅ Submission file saved: {output_csv}")

    return    '''
"""
test_csv = "test.csv"

test_img_root = "Test"
sample_submission_csv = "sample_submission.csv"
output_csv = "submission.csv"

class_names = ["cat", "dog", "panda"]

device = "cuda" if torch.cuda.is_available() else "cpu"
trained_model.eval()
trained_model.to(device)

# read test.vsv
test_df = pd.read_csv(test_csv)
img_ids = test_df["ID"].tolist()

# 读取 sample_submission 只为了获取正确的列名
sample_df = pd.read_csv(sample_submission_csv)
expected_columns = sample_df.columns.tolist()

# 定义 transform（和训练保持一致）
test_transform = image_common_transform(img_size=img_size, mean=mean, std=std)

predictions = []

with torch.no_grad():
    for img_id in img_ids:
        img_path = os.path.join(test_img_root, img_id)

        image = Image.open(img_path).convert("RGB")
        image = test_transform(image).unsqueeze(0).to(device)
        output = trained_model(image)
        pred_idx = torch.argmax(F.softmax(output, dim=1), dim=1).item()

        predictions.append(class_names[pred_idx])

# === 关键：生成与 sample_submission.csv 相同格式的 DataFrame ===
submission = pd.DataFrame({
    "ID": img_ids,
    "CLASS": predictions
})

# 保证列顺序和 sample_submission 一样
submission = submission[expected_columns]

# 保存
submission.to_csv(output_csv, index=False)
print(f"✅ Submission file saved: {output_csv}")
"""