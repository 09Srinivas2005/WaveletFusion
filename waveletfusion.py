"""
WaveletFusion - original research implementation (3-fold variant).

Converted from the authors' notebook KFold/Embrapa/Embrapa (1).ipynb.
Only the configuration block below, the dataset-name/path/class-count
placeholders and the notebook cell layout were changed. Model, wavelet,
training, evaluation and explainability code is as in the notebook.
See Documentation/Reproducibility_Notes.md before using any numbers.

Paper: https://doi.org/10.1016/j.eswa.2025.127947
"""
import os

# ---------------------------------------------------------------------------
# CONFIGURATION - edit for your dataset and machine
# ---------------------------------------------------------------------------
DATASET_NAME = "Embrapa"   # used in output and checkpoint file names
NUM_CLASSES  = 93          # must equal the number of class folders in DATA_DIR
DATA_DIR     = os.path.abspath("data/Embrapa/train")     # ImageFolder layout: one folder per class
TEST_FOLDER  = os.path.abspath("data/Embrapa/xai_images")  # images named <class>.jpg or Original_<class>.jpg
OUTPUT_DIR   = os.path.abspath("outputs/Embrapa")        # checkpoints and results (use one per dataset)

# Optional dataset preparation (cells 2 and 3 of the notebook). Off by default.
RUN_EXTRACT  = False
ZIP_PATH     = "data/Embrapa.zip"
EXTRACT_DIR  = "data"
RUN_MERGE    = False       # WARNING: MOVES files from VALID_DIR into TRAIN_DIR
TRAIN_DIR    = os.path.abspath("data/Embrapa/train")
VALID_DIR    = os.path.abspath("data/Embrapa/test")
# ---------------------------------------------------------------------------
import os
import torch
import torch.nn as nn
import torchvision
from torchvision import models
from torch.nn import functional as F
from functools import partial
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Dataset, random_split, Subset
from PIL import Image
import numpy as np
from sklearn import metrics
import pandas as pd
from skimage.color import rgb2lab, rgb2ycbcr
from sklearn.metrics import precision_recall_curve, auc
import matplotlib.pyplot as plt
import albumentations as alt
from albumentations.pytorch import ToTensorV2 as ToTensor

import random
import cv2
from lime import lime_image
from lime.wrappers.scikit_image import SegmentationAlgorithm
from skimage.segmentation import mark_boundaries

from ptflops import get_model_complexity_info

from sklearn.manifold import TSNE

import pywt

from fvcore.nn import FlopCountAnalysis
import time
from sklearn.model_selection import KFold


################################################
# Model - start
################################################
# Converts to multiple color spaces and concatenates them, returns a tensor
class RGB2MultiConcat:
    def __call__(self, img):
        rgb_img = np.array(img.convert('RGB'))
        hsv_img = np.array(img.convert('HSV'))
        lab_img = rgb2lab(rgb_img)
        ycbcr_img = rgb2ycbcr(rgb_img)
        gray_img = np.array(img.convert('L'))

        gray_img = np.expand_dims(gray_img, axis=2)
        
        concat_img = np.concatenate((rgb_img, hsv_img, lab_img, ycbcr_img, gray_img), axis=2)
        concat_tensor = torch.tensor(concat_img, dtype=torch.float32).permute(2, 0, 1)
        return concat_tensor

class Encoder(nn.Module):
    def __init__(self, number_of_channels, num_classes, pretrained = True):
        super(Encoder, self).__init__()
        resnet34_4_channel = get_arch(18, number_of_channels)
        model = resnet34_4_channel(pretrained)    
        self.backbone = model
        self._freeze_model()

    def _freeze_model(self):
        for p in self.backbone.fc.parameters():
            p.requires_grad = False
        for p in self.backbone.avgpool.parameters():
            p.requires_grad = False

    def forward(self, x):
        outs = []
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        outs.append(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        outs.append(x)
        x = self.backbone.layer2(x)
        outs.append(x)
        x = self.backbone.layer3(x)
        outs.append(x)
        x = self.backbone.layer4(x)
        outs.append(x)
        return tuple(outs)

def _make_res_layer(block, num_residual_blocks, in_channels, out_channels, stride=1):
    identity_downsample = None
    layers = []

    if stride != 1 or in_channels != out_channels:
        identity_downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
            nn.BatchNorm2d(out_channels))

    layers.append(block(in_channels, out_channels, identity_downsample, stride))
    in_channels = out_channels
    in_channels = out_channels

    for i in range(num_residual_blocks - 1):
        layers.append(block(in_channels, out_channels))

    return nn.Sequential(*layers)
            
# Decoder class definition
class DeCoder(nn.Module):
    def __init__(self, number_of_channels):
        super(DeCoder, self).__init__()
        self.in_channels = (64, 64, 129, 258, 516)
        self.out_channels = (516, 258, 129, 64, 64, number_of_channels)
        self.res_layers = []
        self.conv1x1 = []
        self.conv2x2 = []
        self._make_layers()

    def _make_layers(self):
        for i in range(len(self.in_channels)-1, -1, -1):
            res_layer = _make_res_layer(
                            block=BasicBlock,
                            num_residual_blocks=2,
                            in_channels=128 if (i <= 2 and i!=0) else self.in_channels[i],
                            out_channels=self.out_channels[-(i+1)],
                            stride=1)
            out_planes = self.in_channels[i] if i < 2 else int(self.in_channels[i]//2)
            conv2x2 = nn.Sequential(
                nn.Conv2d(self.in_channels[i], out_planes, kernel_size=2, bias=False),
                nn.InstanceNorm2d(out_planes),
                nn.ReLU(inplace=True))

            conv1x1 = nn.Sequential(
                nn.Conv2d(in_channels=128 if (i <= 2 and i!=0) else self.in_channels[i],
                          out_channels=self.out_channels[-(i+1)],
                          kernel_size=1,
                          bias=False),
                nn.InstanceNorm2d(self.out_channels[-(i+1)]))
            self.res_layers.append(res_layer)
            self.conv2x2.append(conv2x2)
            self.conv1x1.append(conv1x1)
        self.res_layers = nn.ModuleList(self.res_layers)
        self.conv2x2 = nn.ModuleList(self.conv2x2)
        self.conv1x1 = nn.ModuleList(self.conv1x1)

    def forward(self, x):
        assert len(x) == len(self.in_channels)

        out = x[-1]
        outs = []
        outs.append(out)

        for i in range(len(self.in_channels)):
            out = F.interpolate(out, scale_factor=2, mode='nearest')
            out = F.pad(out, [0, 1, 0, 1])
            out = self.conv2x2[i](out)
            if i < 4:
                out = torch.cat([out, x[-(i+2)]], dim=1)
            identity = self.conv1x1[i](out)
            out = self.res_layers[i](out) + identity
            outs.append(out)
        outs[-1] = torch.tanh(outs[-1])
        return outs

# BasicBlock and ResNet classes for building the ResNet model
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.identity_downsample = identity_downsample

    def forward(self, x):
        identity = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)

        if self.identity_downsample is not None:
            identity = self.identity_downsample(identity)

        x += identity
        x = self.relu(x)
        return x

resnet_models = {18: torchvision.models.resnet18,
                 34: torchvision.models.resnet34,
                 50: torchvision.models.resnet18,
                 101: torchvision.models.resnet101,
                 152: torchvision.models.resnet152}

class Resnet_multichannel(nn.Module):
    def __init__(self, pretrained=True, encoder_depth=34, num_in_channels=4, num_classes=38):
        super().__init__()

        if encoder_depth not in [18, 34, 50, 101, 152]:
            raise ValueError(f"Encoder depth {encoder_depth} specified does not match any existing Resnet models")

        model = resnet_models[encoder_depth](pretrained)

        self.conv1 = self.increase_channels(model.conv1, num_in_channels)

        self.bn1 = model.bn1
        self.relu = model.relu
        self.maxpool = model.maxpool
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4
        self.avgpool = model.avgpool
        self.fc = model.fc
        #self.fc = nn.Linear(model.fc.in_features, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc()

        return x

    def increase_channels(self, m, num_channels=None, copy_weights=0):
        # number of input channels the new module should have
        new_in_channels = num_channels if num_channels is not None else m.in_channels + 1
        bias = False if m.bias is None else True

        # Creating new Conv2d layer
        new_m = nn.Conv2d(in_channels=new_in_channels,
                          out_channels=m.out_channels,
                          kernel_size=m.kernel_size,
                          stride=m.stride,
                          padding=m.padding,
                          bias=bias)

        # Copying the weights from the old to the new layer
        new_m.weight[:, :m.in_channels, :, :].data[:, :m.in_channels, :, :] = m.weight.clone()

        #Copying the weights of the `copy_weights` channel of the old layer to the extra channels of the new layer
        for i in range(new_in_channels - m.in_channels):
            channel = m.in_channels + i
            new_m.weight[:, channel:channel+1, :, :].data[:, channel:channel+1, :, :] = m.weight[:, copy_weights:copy_weights+1, : :].clone()
        new_m.weight = nn.Parameter(new_m.weight)

        return new_m

def get_arch(encoder_depth, num_in_channels):
    return partial(Resnet_multichannel, encoder_depth=encoder_depth, num_in_channels=num_in_channels)

class Classifier(nn.Module):

    def __init__(self, num_classes = 38, drop_ratio = 0.5, number_of_channels=13):

        super(Classifier, self).__init__()
        #self.resnet18 = models.resnet18(pretrained=False)
        resnet34_4_channel = get_arch(18, number_of_channels)

        # use resnet34_4_channels(False) to get a non pretrained model
        model = resnet34_4_channel(True)
        self.resnet18 = model
        self.resnet18.fc = nn.Linear(self.resnet18.fc.in_features, num_classes)
        self.dropout = nn.Dropout(drop_ratio)

    def forward(self, x):
        x = self.resnet18.conv1(x)
        x = self.resnet18.bn1(x)
        x = self.resnet18.relu(x)
        x = self.resnet18.layer1(x)
        x = self.resnet18.layer2(x)
        x = self.resnet18.layer3(x)
        x = self.resnet18.layer4(x)
        x = self.resnet18.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.resnet18.fc(x)
        return x

def apply_swt(image):
    coeffs = pywt.swt2(image.cpu().numpy(), wavelet='haar', level=1, start_level=0, axes=(-2, -1))
    cA, (cH, cV, cD) = coeffs[0]
    swt_image = torch.cat([torch.tensor(cA), torch.tensor(cH), torch.tensor(cV), torch.tensor(cD)], dim=1)
    return swt_image.to(image.device)

def apply_dwt(image):
    
    cA, (cH, cV, cD) = pywt.dwt2(image.cpu().numpy(), 'haar')
    
    dwt_image = torch.cat([torch.tensor(cA), torch.tensor(cH)], dim=1)
    return dwt_image.to(image.device)

class ToGrayscale:
    def __call__(self, tensor):
        R, G, B = tensor[:, 0, :, :], tensor[:, 1, :, :], tensor[:, 2, :, :]
        grayscale = 0.299 * R + 0.587 * G + 0.114 * B
        return grayscale.unsqueeze(1)

# UNetResNet18 definition
class UNetResNet18(nn.Module):
    def __init__(self):
        super(UNetResNet18, self).__init__()
        self.encoder = Encoder(3, NUM_CLASSES)
        self.decoder = DeCoder(3)
        self.resnet = Classifier(num_classes = NUM_CLASSES, number_of_channels=3)
        

    def forward(self, x):
        enc_out = self.encoder(x)
        
        enc_outs = list(enc_out)
        to_grayscale = ToGrayscale()
        swt_image = apply_swt(to_grayscale(x))
        swt_images_resized = F.interpolate(swt_image, size=enc_outs[-1].shape[2:], mode='nearest')
        
        dwt_image = apply_dwt(to_grayscale(x))
        dwt_images_resized = F.interpolate(dwt_image, size=enc_outs[-2].shape[2:], mode='nearest')
        
        #to_grayscale_resized1 = F.interpolate(to_grayscale(x), size=enc_outs[-2].shape[2:], mode='nearest')
        to_grayscale_resized2 = F.interpolate(to_grayscale(x), size=enc_outs[-3].shape[2:], mode='nearest')
        
        
        enc_outs[-1] = torch.cat([enc_outs[-1], swt_images_resized], dim=1)  # Concatenate SWT components (4 channels) to (512, 8, 8)
        enc_outs[-2] = torch.cat([enc_outs[-2], dwt_images_resized], dim=1)  # Concatenate SWT components (4 channels) to (256, 16, 16)
        enc_outs[-3] = torch.cat([enc_outs[-3], to_grayscale_resized2], dim=1)
        
        
        dec_outs = self.decoder(enc_outs)
        
        resnet_out = self.resnet(dec_outs[-1])
        return dec_outs, resnet_out
################################################
# Model - end
################################################


################################################
# CheckPoints Load and Save - start
################################################
# Function to save a checkpoint
def save_checkpoint(epoch, model, optimizer, filename=f'CP-PT_{DATASET_NAME}_SWT2_Level1_RGB_NO_Albumentation.pth'):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }
    torch.save(checkpoint, filename)

# Function to load a checkpoint
def load_checkpoint(model, optimizer, filename=f'CP-PT_{DATASET_NAME}_SWT2_Level1_RGB_NO_Albumentation.pth'):
    if os.path.isfile(filename):
        checkpoint = torch.load(filename)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        return checkpoint['epoch']
    return 0
################################################
# CheckPoints Load and Save - end
################################################


################################################
# Calculate all Metrics - start
################################################
def calculate_acc(gt_y, pred_y, epoch, result_file):
    y_score = np.eye(len(np.unique(gt_y)))[pred_y]

    auc = metrics.roc_auc_score(gt_y, y_score, multi_class='ovr')
    acc = metrics.accuracy_score(gt_y, pred_y)
    recall = metrics.recall_score(gt_y, pred_y, average='weighted')
    f1_score = metrics.f1_score(gt_y, pred_y, average='weighted')
    precision = metrics.precision_score(gt_y, pred_y, average='weighted')
    print('auc : %.4f, acc : %.4f, precision : %.4f, recall : %.4f, f1_score : %.4f' % \
          (auc, acc, precision, recall, f1_score))
    auc_report = 'auc : %.4f, acc : %.4f, precision : %.4f, recall : %.4f, f1_score : %.4f' % \
                 (auc, acc, precision, recall, f1_score)
    print('%s gt vs. pred %s' % ('-' * 36, '-' * 36))
    print(metrics.classification_report(gt_y, pred_y, digits=4))
    print(metrics.confusion_matrix(gt_y, pred_y))
    print('-' * 85)
    result_file = result_file.replace(".txt", ".csv")
    report = metrics.classification_report(gt_y, pred_y, output_dict=True)
    df = pd.DataFrame(report).transpose()
    df.to_csv(result_file, mode='a', index=True)
    with open(result_file, 'a') as f:
        f.write("-------------------------------------------------------\n")
        f.write(f"Epoch: {epoch}\n")
        f.write(auc_report)
        f.write("\n")
        f.write(np.array2string(metrics.confusion_matrix(gt_y, pred_y), separator=', '))
        f.write("\n-------------------------------------------------------\n")
    return acc
################################################
# Calculate all Metrics - end
################################################


################################################
# Visualize Decoder output - start
################################################
def visualize_dec_outs(inputs, model, dec_outs, epoch, fold, name=""):
    # Prepare the input image (only first three channels RGB)
    input_image = inputs[0][:3, :, :]
    input_image_np_rgb = input_image.cpu().numpy().transpose((1, 2, 0))[:, :, :3]
    input_image_np_rgb = (input_image_np_rgb - input_image_np_rgb.min()) / (input_image_np_rgb.max() - input_image_np_rgb.min())
    
    # Apply Laplacian filter to the input image
    input_image_np_rgb_uint8 = (input_image_np_rgb * 255).astype(np.uint8)
    input_image_gray = cv2.cvtColor(input_image_np_rgb_uint8, cv2.COLOR_RGB2GRAY)
    input_image_laplacian = cv2.Laplacian(input_image_gray, ddepth=cv2.CV_64F, ksize=3)
    input_image_laplacian_8u = cv2.convertScaleAbs(input_image_laplacian)
    
    # Save the input image
    input_image_path = f"{OUTPUT_DIR}/dec_outs/Fold_{fold+1}_input_original_image_{name}_{epoch}.jpg"
    #plt.imsave(input_image_path, input_image_np_rgb)
    
    first_3_channels = dec_outs[-1][:, :3, :, :]
    count = 0
    for i, image_tensor in enumerate(first_3_channels):
        input_image = inputs[i][:3, :, :]
        input_image_np_rgb = input_image.cpu().numpy().transpose((1, 2, 0))[:, :, :3]
        input_image_np_rgb = (input_image_np_rgb - input_image_np_rgb.min()) / (input_image_np_rgb.max() - input_image_np_rgb.min())

        # Convert from PyTorch tensor to NumPy array
        image_np = image_tensor.permute(1, 2, 0).detach().cpu().numpy()  # Shape: [256, 256, 3]
        
        # Scale the image from [0, 1] to [0, 255] and normalize
        #dec_original_image = np.clip(image_np, 0, 1)  # Ensure values are within [0, 1]
        dec_original_image = (image_np - image_np.min()) / (image_np.max() - image_np.min())
        dec_original_image = np.clip(dec_original_image, 0, 1)

        
        # Save the original image using plt
        dec_original_path = f"{OUTPUT_DIR}/dec_outs/Fold_{fold+1}_dec_original_image_{name}_{epoch}-{count}.jpg"
        plt.imsave(dec_original_path, dec_original_image)
        print(f"Decoder Original image saved at {dec_original_path}")
        
        # Convert to grayscale for Laplacian filtering
        dec_original_image_uint8 = (dec_original_image * 255).astype(np.uint8)
        gray = cv2.cvtColor(dec_original_image_uint8, cv2.COLOR_RGB2GRAY)
        
        # Apply Laplacian filter
        dec_laplacian = cv2.Laplacian(gray, ddepth=cv2.CV_64F, ksize=3)
        dec_laplacian_8u = cv2.convertScaleAbs(dec_laplacian)
        
        # Save the Laplacian-filtered image
        dec_laplacian_path = f"{OUTPUT_DIR}/dec_outs/Fold_{fold+1}_dec_laplacian_image_{name}_{epoch}.jpg"
        #plt.imsave(dec_laplacian_path, dec_laplacian_8u, cmap='gray')
        #print(f"Laplacian-filtered image saved at {dec_laplacian_path}")
        
        # Plot and save all images as a subplot figure
        fig, axes = plt.subplots(1, 4, figsize=(16, 8))
        axes[0].imshow(input_image_np_rgb)
        axes[0].set_title("Input Image")
        axes[0].axis("off")
        
        axes[1].imshow(dec_original_image)
        axes[1].set_title("Dec_Original Image")
        axes[1].axis("off")
        
        axes[2].imshow(dec_laplacian_8u, cmap='gray')
        axes[2].set_title("Dec_Laplacian Filtered (Dec_Original)")
        axes[2].axis("off")
        
        axes[3].imshow(input_image_laplacian_8u, cmap='gray')
        axes[3].set_title("Laplacian Filtered (Input)")
        axes[3].axis("off")
        
        subplot_path = f"{OUTPUT_DIR}/dec_outs/Fold_{fold+1}_combined_visualization_{name}_{epoch}-{count}.jpg"
        plt.tight_layout()
        plt.savefig(subplot_path)
        print(f"Fold_{fold+1}_Combined subplot image saved at {subplot_path}")
        plt.close(fig)
        count+=1
        if count==1:
            break
################################################
# Visualize Decoder output - end
################################################


################################################
# Training - start
################################################
# Training function with progress print statements, checkpoint saving, and metric plotting
def train_model(model, train_loader, valid_loader, criterion, optimizer, num_epochs, checkpoint_file, fold):
    model.train()
    start_epoch = load_checkpoint(model, optimizer, checkpoint_file)
    if start_epoch > 0:
        print(f'Resuming training from epoch {start_epoch + 1}')
    metrics = load_metrics_from_csv(filename=f'Fold_{fold+1}_metrics_data.csv')

    # Initialize lists to store metrics
    train_losses = []
    valid_losses = []
    train_accuracies = []
    valid_accuracies = []

    for epoch in range(start_epoch+1, num_epochs+1):
        running_loss = 0.0
        correct = 0
        total = 0
        model.train()
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            dec_outs, outputs = model(inputs)
            
            if batch_idx == 0:
                visualize_dec_outs(inputs, model, dec_outs, epoch, fold)
            
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if batch_idx % 10 == 0:  # Print every 100 batches
                print(f'Fold_{fold+1}_Epoch {epoch}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}')

        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct / total
        print(f'Fold_{fold+1}_Epoch {epoch}/{num_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}')

        # Store training metrics
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_accuracy)

        # Save the checkpoint after each epoch
        save_checkpoint(epoch, model, optimizer, checkpoint_file)
        print(f'Fold_{fold+1}_Checkpoint saved at epoch {epoch + 1}')

        _, _, _, val_loss, val_accuracy = validate_model(model, valid_loader, criterion, fold, epoch, result_file=f'Fold_{fold+1}_{DATASET_NAME}ValidationResults.txt')
        valid_losses.append(val_loss)
        valid_accuracies.append(val_accuracy)

        # Append new metrics to the existing metrics
        metrics['train_losses'].extend(train_losses)
        metrics['valid_losses'].extend(valid_losses)
        metrics['train_accuracies'].extend(train_accuracies)
        metrics['valid_accuracies'].extend(valid_accuracies)

        # Save updated metrics
        save_metrics_to_csv(metrics, filename=f'Fold_{fold+1}_metrics_data.csv')

        # Plot the metrics
        plot_metrics(metrics, filename=f'Fold_{fold+1}_metrics_data.png')
        
        # Clear the lists for the next epoch
        train_losses.clear()
        valid_losses.clear()
        train_accuracies.clear()
        valid_accuracies.clear()
################################################
# Training - end
################################################


################################################
# PR-Curve - start
################################################
from sklearn.preprocessing import label_binarize
import torch
import numpy as np
import pandas as pd
import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc

def plot_precision_recall_multiclass(y_true, y_pred_probs, fold):
    """
    Plot Precision-Recall curves for each class and include micro and macro averages.
    """
    num_classes = y_pred_probs.shape[1]
    y_true_binarized = label_binarize(y_true, classes=np.arange(num_classes))
    
    plt.figure(figsize=(10, 8))
    
    # Per-class PR curves
    for i in range(num_classes):
        precision, recall, _ = precision_recall_curve(y_true_binarized[:, i], y_pred_probs[:, i])
        pr_auc = auc(recall, precision)
        plt.plot(recall, precision, marker='.', label=f'Class {i} PR AUC = {pr_auc:.2f}')
    
    # Micro-average PR curve
    precision_micro, recall_micro, _ = precision_recall_curve(y_true_binarized.ravel(), y_pred_probs.ravel())
    pr_auc_micro = auc(recall_micro, precision_micro)
    plt.plot(recall_micro, precision_micro, linestyle='--', color='purple', label=f'Micro-average PR AUC = {pr_auc_micro:.2f}')
    
    # Macro-average PR curve
    all_precisions = []
    all_recalls = []
    for i in range(num_classes):
        precision, recall, _ = precision_recall_curve(y_true_binarized[:, i], y_pred_probs[:, i])
        all_precisions.append(precision)
        all_recalls.append(recall)
    
    all_precisions = np.array([np.interp(np.linspace(0, 1, 100), recall[::-1], precision[::-1]) for precision, recall in zip(all_precisions, all_recalls)])
    precision_macro = np.mean(all_precisions, axis=0)
    recall_macro = np.linspace(0, 1, 100)
    pr_auc_macro = auc(recall_macro, precision_macro)
    plt.plot(recall_macro, precision_macro, linestyle=':', color='orange', label=f'Macro-average PR AUC = {pr_auc_macro:.2f}')
    
    # Plot settings
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve for Multi-Class Classification')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid()
    plt.savefig(f'Fold_{fold}_precision_recall_curve_multiclass.png', bbox_inches='tight')
    #plt.show()
    plt.close()
################################################
# PR-Curve - end
################################################

    
################################################
# Validation - start
################################################
def validate_model(model, valid_loader, criterion, fold, epoch=-1, result_file = f"PT_{DATASET_NAME}_SWT2_Level1_RGB_NO_Albumentation.txt"):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    originallabels = []
    predictedlabels = []
    all_pred_probs = []

    with torch.no_grad():
        for inputs, labels in tqdm.tqdm(valid_loader, desc="Validating"):
            inputs, labels = inputs.to(device), labels.to(device)
            _, outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            originallabels.extend(labels.cpu().numpy())
            predictedlabels.extend(predicted.cpu().numpy())
            pred_probs = torch.softmax(outputs, dim=1).cpu().numpy()
            all_pred_probs.extend(pred_probs)
    
    val_loss /= len(valid_loader)
    accuracy = correct / total
    print(f'Validation Loss: {val_loss:.4f}, Accuracy: {accuracy:.4f}')

    originallabels = np.array(originallabels)
    all_pred_probs = np.array(all_pred_probs)

    
    
    acc = calculate_acc(originallabels, predictedlabels, epoch, result_file)
    print(f"Fold_{fold+1}_Accuracy: ", acc)

    return originallabels, predictedlabels, all_pred_probs, val_loss, accuracy
################################################
# Validation - end
################################################


################################################
# Train VS Val Plot - start
################################################
# Function to plot training vs validation metrics and save the plot
import os
import csv
import matplotlib.pyplot as plt
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def save_metrics_to_csv(data, filename='metrics_data.csv'):
    with open(filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['epoch', 'train_loss', 'valid_loss', 'train_accuracy', 'valid_accuracy'])
        for i in range(len(data['train_losses'])):
            writer.writerow([i+1, data['train_losses'][i], data['valid_losses'][i], data['train_accuracies'][i], data['valid_accuracies'][i]])

def load_metrics_from_csv(filename='metrics_data.csv'):
    if os.path.exists(filename):
        with open(filename, mode='r') as file:
            reader = csv.DictReader(file)
            data = {'train_losses': [], 'valid_losses': [], 'train_accuracies': [], 'valid_accuracies': []}
            for row in reader:
                data['train_losses'].append(float(row['train_loss']))
                data['valid_losses'].append(float(row['valid_loss']))
                data['train_accuracies'].append(float(row['train_accuracy']))
                data['valid_accuracies'].append(float(row['valid_accuracy']))
            return data
    return {'train_losses': [], 'valid_losses': [], 'train_accuracies': [], 'valid_accuracies': []}

def plot_metrics(metrics, filename=f'PLOT_PT_{DATASET_NAME}_SWT2_Level1_RGB_NO_Albumentation.png'):
    epochs = range(1, len(metrics['train_losses']) + 1)

    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, metrics['train_losses'], 'bo-', label='Training loss')
    plt.plot(epochs, metrics['valid_losses'], 'ro-', label='Validation loss')
    plt.title('Training and validation loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, metrics['train_accuracies'], 'bo-', label='Training accuracy')
    plt.plot(epochs, metrics['valid_accuracies'], 'ro-', label='Validation accuracy')
    plt.title('Training and validation accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
################################################
# Train VS Val Plot - end
################################################


################################################
# Custom Dataset to load images with augmentation - start
################################################
class CustomDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.classes = sorted(os.listdir(data_dir))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.image_paths = []
        self.labels = []
        for cls_name in self.classes:
            cls_dir = os.path.join(data_dir, cls_name)
            if os.path.isdir(cls_dir):
                for fname in os.listdir(cls_dir):
                    self.image_paths.append(os.path.join(cls_dir, fname))
                    self.labels.append(self.class_to_idx[cls_name])
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')

        # Apply Albumentations transformations
        if self.transform:
            augmented = self.transform(image=np.array(image))
            image = augmented['image']

        # Convert to Multi-channel tensor
        image = RGB2MultiConcat()(Image.fromarray(np.uint8(image.permute(1, 2, 0).numpy() * 255)))

        label = self.labels[idx]
        return image, label
################################################
# Custom Dataset to load images with augmentation - end
################################################

    
################################################
    # GradCam Implementation - start
################################################
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []

        self.hook_handles.append(
            self.target_layer.register_forward_hook(self.save_activation)
        )
        self.hook_handles.append(
            self.target_layer.register_full_backward_hook(self.save_gradient)
        )

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x):
        self.model.zero_grad()
        _, output = self.model(x)
        class_idx = torch.argmax(output).item()
        loss = output[0, class_idx]
        loss.backward()

        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        activations = self.activations[0]

        for i in range(activations.shape[0]):
            activations[i, :, :] *= pooled_gradients[i]

        heatmap = torch.mean(activations, dim=0).cpu().numpy()
        heatmap = np.maximum(heatmap, 0)
        heatmap = cv2.resize(heatmap, (x.shape[2], x.shape[3]))
        heatmap -= np.min(heatmap)
        heatmap /= (np.max(heatmap) + 1e-8) 
        heatmap = np.nan_to_num(heatmap)

        return heatmap, class_idx

    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()

# Visualize Grad-CAM for a sample image and save the result
def visualize_gradcam_and_save(model, img, target_layer, save_path):
    gradcam = GradCAM(model, target_layer)
    img_tensor = img.unsqueeze(0).to(device)

    heatmap, class_idx = gradcam(img_tensor)
    gradcam.remove_hooks()

    heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    img = img.cpu().numpy().transpose(1, 2, 0)
    img = img * 0.5 + 0.5  # denormalize

    superimposed_img = heatmap + img
    superimposed_img /= np.max(superimposed_img)

    # Save the superimposed image
    cv2.imwrite(save_path, np.uint8(255 * superimposed_img))
################################################
    # GradCam Implementation - end
################################################


##################################################
#Parameters, GFlops, Time, Memory, FPS - start
##################################################
def get_flops_and_params(model, input_size):
    flops, params = get_model_complexity_info(model, input_size, as_strings=True, print_per_layer_stat=True)
    print(f"FLOPs: {flops}")
    print(f"Parameters: {params}")

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Non-Trainable Parameters: {non_trainable_params:,}")

    return total_params, trainable_params, non_trainable_params

def compute_flops(model, input_shape=(1, 3, 224, 224)):  # Example input shape
        inputs = torch.randn(input_shape).to(next(model.parameters()).device)
        flops = FlopCountAnalysis(model, inputs)
        print(f"Total FLOPs: {flops.total() / 1e9:.2f} GFLOPS")

def compute_memory(model):
    total_memory = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    print(f"Estimated Model Memory: {total_memory:.2f} MB")

def compute_fps(model, input_shape=(1, 3, 224, 224), runs=100):
    model.eval()
    inputs = torch.randn(input_shape).to(next(model.parameters()).device)

    # Warm-up (to avoid cold-start effects)
    with torch.no_grad():
        for _ in range(10):
            model(inputs)

    # Measure FPS
    start_time = time.time()
    with torch.no_grad():
        for _ in range(runs):
            model(inputs)
    end_time = time.time()

    avg_time = (end_time - start_time) / runs
    fps = 1 / avg_time
    print(f"FPS: {fps:.2f}")
##################################################
#Parameters, GFlops, Time, Memory, FPS - end
##################################################

################################################
# ScoreCam Implementation - start
################################################
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

class CamExtractor():
    """
    Extracts CAM features from the full model (UNetResNet18: encoder → SWT, DWT, grayscale → decoder → classifier).
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer  # This should be "layer4" of ResNet

    def forward_pass(self, x):
        """
        Forward pass through UNetResNet18 and extract activations from target layer.
        """
        conv_output = None
        
        # Full model forward pass
        dec_outs, resnet_out = self.model(x)

        # Extract activation maps from ResNet (layer4)
        x = self.model.resnet.resnet18.conv1(dec_outs[-1])
        x = self.model.resnet.resnet18.bn1(x)
        x = self.model.resnet.resnet18.relu(x)
        x = self.model.resnet.resnet18.layer1(x)
        x = self.model.resnet.resnet18.layer2(x)
        x = self.model.resnet.resnet18.layer3(x)
        x = self.model.resnet.resnet18.layer4(x)  # Extract features from this layer
        conv_output = x  # Save feature maps for ScoreCAM
        
        x = self.model.resnet.resnet18.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.model.resnet.resnet18.fc(x)

        return conv_output, x


class ScoreCam():
    """
    Generates Class Activation Maps using ScoreCAM.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.model.eval()
        self.extractor = CamExtractor(self.model, target_layer)

    def generate_cam(self, input_image, target_class=None):
        """
        Generates a ScoreCAM heatmap.
        """
        # Forward pass through full model
        conv_output, model_output = self.extractor.forward_pass(input_image)

        if target_class is None:
            target_class = torch.argmax(model_output).item()

        target = conv_output[0]  # Get activation maps
        cam = np.ones(target.shape[1:], dtype=np.float32)

        # Iterate through feature maps
        for i in range(len(target)):
            saliency_map = torch.unsqueeze(torch.unsqueeze(target[i, :, :], 0), 0)
            saliency_map = F.interpolate(saliency_map, size=(256, 256), mode='bilinear', align_corners=False)

            if saliency_map.max() == saliency_map.min():
                continue

            # Normalize feature map
            norm_saliency_map = (saliency_map - saliency_map.min()) / (saliency_map.max() - saliency_map.min())

            # Compute importance weight
            detached_saliency_map = (input_image * norm_saliency_map).detach()
            w = F.softmax(self.extractor.forward_pass(detached_saliency_map)[1], dim=1)[0][target_class]
            cam += w.data.detach().cpu().numpy() * target[i, :, :].data.detach().cpu().numpy()
        # Post-processing
        cam = np.maximum(cam, 0)
        cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam))
        cam = np.uint8(cam * 255)
        cam = np.uint8(Image.fromarray(cam).resize((input_image.shape[2], input_image.shape[3]), Image.LANCZOS)) / 255

        return cam
################################################
# ScoreCam Implementation - end
################################################

################################################
# Get Decoder Output for specific Images - start
################################################
class DecOut():
    def __init__(self, model):
        self.model = model
        self.model.eval()
    def get_dec_out(self, x, image_name, fold):
        dec_out, _ = self.model(x)
        visualize_dec_outs(x, model, dec_out, epoch=-1, fold=fold, name=image_name)
################################################
# Get Decoder Output for specific Images - start
################################################    

    
################################################
# Optional dataset preparation (notebook cells 2 and 3)
################################################
if __name__ == '__main__' and RUN_EXTRACT:
    import zipfile
    import os

    # Specify the path to your ZIP file
    zip_path = ZIP_PATH

    # Specify the directory where you want to extract the contents
    extract_path = EXTRACT_DIR

    # Create the extraction directory if it doesn't exist
    if not os.path.exists(extract_path):
        os.makedirs(extract_path)

    # Unzip the file
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)

    print("Extraction complete!")

if __name__ == '__main__' and RUN_MERGE:
    import os
    import shutil

    def merge_folders(train_dir, valid_dir):
        # Iterate through subfolders in the validation directory
        for subfolder in os.listdir(valid_dir):
            valid_subfolder_path = os.path.join(valid_dir, subfolder)
            train_subfolder_path = os.path.join(train_dir, subfolder)

            # Create the subfolder in the train directory if it doesn't exist
            if not os.path.exists(train_subfolder_path):
                os.makedirs(train_subfolder_path)

            # Move images from the validation subfolder to the train subfolder
            for file_name in os.listdir(valid_subfolder_path):
                src_file = os.path.join(valid_subfolder_path, file_name)
                dst_file = os.path.join(train_subfolder_path, file_name)
                shutil.move(src_file, dst_file)

    # Usage
    train_directory = TRAIN_DIR
    valid_directory = VALID_DIR

    merge_folders(train_directory, valid_directory)


# Main script
if __name__ == '__main__':
    # Added for standalone use: the notebook expected these folders to exist
    for _sub in ('dec_outs', 'ScoreCAM'):
        os.makedirs(os.path.join(OUTPUT_DIR, _sub), exist_ok=True)
    os.chdir(OUTPUT_DIR)  # relative result files are written here

    base_dir = DATA_DIR
    test_folder = TEST_FOLDER #Images for generating dec_outs, ScoreCAM, Lime, GradCAM

    # Define the directories for train, validation
    #train_dir = os.path.join(base_dir, 'train')
    #valid_dir = os.path.join(base_dir, 'valid')

#    train_transform = alt.Compose(
#        [
#            alt.Resize(256, 256, p=1),
#            alt.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.2),
#            alt.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
            # alt.CoarseDropout(10),
            # alt.Rotate(30),
#            alt.Normalize(),
            
#            ToTensor(),
#        ]
#    )

#    valid_transform = alt.Compose(
#        [
#            alt.Resize(256, 256, p=1),
#            alt.Normalize(),
            
#            ToTensor(),
#        ]
#    )

    # Create datasets
#    train_dataset = CustomDataset(train_dir, transform=train_transform)
#    valid_dataset = CustomDataset(valid_dir, transform=valid_transform)
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        #RGB2MultiConcat(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize for 12 channels
    ])  
    
    dataset = datasets.ImageFolder(root=base_dir, transform=transform)
    classes = dataset.classes
    num_classes = len(classes)
    print("Number of classes:", num_classes)
    
    # Define the 76:24 split ratio
    dataset_size = len(dataset)
    train_ratio = 0.76
    valid_ratio = 0.24
    k_folds = 3
    
    # Shuffle indices (this is to ensure, validation set contains samples of all classes)
    #if the dataset (has 2 samples from each class A,B,C,D) initially has samples are like these [Class A, Class A, Class B, Class B, Class C, Class C, ---]
    #so by shuffle the samples indices are shuffled, that ensures validation set will have samples from all classes.
    indices = np.arange(dataset_size)
    np.random.shuffle(indices)

    # Compute fold sizes
    valid_size = int(valid_ratio * dataset_size)
    train_size = dataset_size - valid_size
    fold_size = valid_size  # Since validation size remains fixed in each fold
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(device)

    # Perform 3-Fold Cross-Validation
    for fold in range(k_folds):
        print(f"\nFold {fold + 1}/{k_folds}")

        # Create validation indices for the current fold
        valid_idx = indices[fold * fold_size : (fold + 1) * fold_size]
        train_idx = np.setdiff1d(indices, valid_idx)

        # Subset dataset
        train_subsampler = Subset(dataset, train_idx)
        val_subsampler = Subset(dataset, valid_idx)
        
        print("train: ", len(train_subsampler))
        print("valid: ", len(val_subsampler))


        # Create DataLoaders
        train_loader = DataLoader(train_subsampler, batch_size=16, shuffle=True, num_workers=0)
        valid_loader = DataLoader(val_subsampler, batch_size=16, shuffle=False, num_workers=0)

        # Initialize model
        model = UNetResNet18().to(device)

        # Define loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

        # Train and validate for the current fold
        num_epochs = 30
        checkpoint_file = f'Fold_{fold+1}_CP-PT_{DATASET_NAME}.pth'
        train_model(model, train_loader, valid_loader, criterion, optimizer, num_epochs, checkpoint_file, fold)

        # Validate and store results
        originallabels, predictedlabels, all_pred_probs, val_loss, val_accuracy = validate_model(
            model, valid_loader, criterion, fold, result_file=f"Test_Statistics_Fold{fold+1}.txt"
        )

    
        '''import csv
        from collections import Counter
        class_counts = Counter([label for _, label in dataset])  # Count occurrences of each class
        total_images = len(dataset)
        dataset_class_statistics = "dataset_class_statistics.csv"
        dataset_class_plot = "dataset_class_plot.png"

        with open(dataset_class_statistics, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Class Name", "Image Count", "Percentage (%)"])  # CSV Header
            class_names = []
            image_counts = []
            for class_idx, count in class_counts.items():
                class_name = dataset.classes[class_idx]
                percentage = (count / total_images) * 100
                #print(f"{class_name}: {count} images ({percentage:.2f}%)") # Print class distribution
                writer.writerow([class_name, count, f"{percentage:.2f}"]) 
                class_names.append(class_name)
                image_counts.append(count)
        print(f"Class distribution saved to {dataset_class_statistics}")

        plt.figure(figsize=(12, 6))
        plt.bar(class_names, image_counts, color='skyblue')
        plt.xlabel("Class Name", fontsize=12)
        plt.ylabel("Number of Images", fontsize=12)
        plt.xticks(rotation=90)  # Rotate class labels for better visibility
        plt.title("Class Distribution in Dataset", fontsize=14)
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.savefig(dataset_class_plot, bbox_inches='tight', dpi=300)  # High-quality image
        print(f"Plot saved as {dataset_class_plot}")
        plt.show()
        '''


        ################################################
        # Call & Save PR-Curve - start
        ################################################
        # Save probabilities and true labels to CSV
        df = pd.DataFrame(all_pred_probs, columns=[f'Prob Class {i}' for i in range(all_pred_probs.shape[1])])
        df['True Labels'] = originallabels
        df.to_csv(f'Fold_{fold+1}_predictions_multiclass.csv', index=False)

        # Call the function to plot precision-recall curves
        plot_precision_recall_multiclass(originallabels, all_pred_probs, fold)
        ################################################
        # Call & Save PR-Curve - start
        ################################################


        ################################################
        # Confusion Matrix - start
        ################################################
        import seaborn as sns
        from sklearn.metrics import confusion_matrix

        def plot_confusion_matrix(gt_y, pred_y, title='Confusion Matrix', cmap='Blues', filename='confusion_matrix.png', normalize=True):
            # Compute confusion matrix
            cm = confusion_matrix(gt_y, pred_y)


            '''original_dataset = train_subsampler.dataset  # Get the original dataset from training
            class_to_idx = original_dataset.class_to_idx  # Dictionary: {"class_name": label}
            print(class_to_idx)
            print(np.unique(gt_y))
            class_labels = class_labels = [k for k, v in sorted(class_to_idx.items(), key=lambda item: item[1])]
            print(class_labels)'''
            class_labels = np.unique(gt_y)

            # Normalize the confusion matrix if required
            if normalize:
                cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)  # Normalize per row

            # Compute per-class accuracy and misclassification
            accuracy_per_class = np.diag(cm)  # Diagonal values (correct predictions)
            misclassification_per_class = 1 - accuracy_per_class  # Misclassification rate

            # Compute overall accuracy and misclassification
            total_accuracy = np.trace(cm) / np.sum(cm)  # Overall accuracy
            total_misclassification = 1 - total_accuracy  # Overall misclassification

            # Create a heatmap
            plt.figure(figsize=(len(class_labels)*2, len(class_labels)*2))
            sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', cmap=cmap, xticklabels=class_labels, yticklabels=class_labels, annot_kws={"size": 14}, square=True)

            # Update title with accuracy and misclassification rate
            plt.xlabel('Predicted Label', fontsize=14, labelpad=10)
            plt.ylabel('True Label', fontsize=14, labelpad=10)
            plt.xticks(fontsize=12)
            plt.yticks(fontsize=12)
            plt.title(f"{title}\nAccuracy: {total_accuracy * 100:.2f}% | Misclassification: {total_misclassification * 100:.2f}%", fontsize=16, pad=10)

            # Print accuracy and misclassification for each class
            print("Class-wise Accuracy and Misclassification Rates:")
            for i, label in enumerate(class_labels):
                print(f"Class {label}: Accuracy = {accuracy_per_class[i] * 100:.2f}%, Misclassification = {misclassification_per_class[i] * 100:.2f}%")

            # Print overall accuracy and misclassification
            print(f"\nOverall Accuracy: {total_accuracy * 100:.2f}%")
            print(f"Overall Misclassification: {total_misclassification * 100:.2f}%")

            # Save the figure
            plt.savefig(filename)
            plt.close()

        # Use predictions(originallabels, predictedlabels) returned after validation
        # Compute and plot confusion matrix
        plot_confusion_matrix(originallabels, predictedlabels, filename=f'Fold_{fold+1}_{DATASET_NAME}_confusion_matrix.png')
        ################################################
        # Confusion Matrix - end
        ################################################

        ################################################
        # Load Images - start
        ################################################
        original_dataset = train_subsampler.dataset  # Get the original dataset from training
        class_to_idx = original_dataset.class_to_idx  # Dictionary: {"class_name": label}

        # Get all image files in the folder (filter supported formats)
        image_files = [f for f in os.listdir(test_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        # Limit to a fixed number of images (default: 10)
        image_files = image_files[:10]
        ################################################
        # Load Images - end
        ################################################

        ################################################
        # LIME - start
        ################################################
        def explain_instance(image, model, num_samples=1000, top_labels=5):
            explainer = lime_image.LimeImageExplainer()
            explanation = explainer.explain_instance(
                image.astype('double'),
                model.predict,  
                top_labels=top_labels,
                hide_color=1,
                num_samples=num_samples
            )
            return explanation

        #valid_dataset is a Subset and was created from an original dataset
        original_dataset = val_subsampler.dataset  # Access the original dataset
        class_names = original_dataset.classes  # Get class names from the original dataset

        transform_norm = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

        # Dictionary to store one image from each class
        class_images = {}

        # Iterate over dataset for 10 images(one from each class).
        for image, label in val_subsampler:
            class_name = class_names[label]
            if class_name not in class_images:
                class_images[class_name] = (image, label)
            if len(class_images) == 10:
                break

        class ModelWrapper:
            def __init__(self, model):
                self.model = model

            def predict(self, image):
                self.model.eval()
                with torch.no_grad():
                    _, output = self.model(torch.tensor(image).permute(0, 3, 1, 2).float().to(device))
                return output.cpu().numpy()

        model_wrapper = ModelWrapper(model)

        # Iterating over each class image
        for image_file in image_files:
            image_path = os.path.join(test_folder, image_file)

            if image_file.startswith("Original_"):
                class_name = image_file.replace("Original_", "")  # Remove only the prefix
            else:
                class_name = image_file  # Keep as is if no "Original_" prefix
            class_name = os.path.splitext(class_name)[0]

            # Ensure the extracted class name matches training labels
            if class_name in class_to_idx:
                label = class_to_idx[class_name]  # Get the correct label
            else:
                print(f"Warning: {class_name} not found in training dataset classes.")
                continue  # Skip if class not found

            image = Image.open(image_path).convert("RGB")  # Open image

            # Apply transformations
            image_tensor = transform(image)
            image = image_tensor.detach().cpu()

            image_np = image.numpy().transpose((1, 2, 0))
            plt.imsave(f'Fold_{fold+1}_Original_{class_name}.jpg', image_np / 2 + 0.5)
            print(f"Fold_{fold+1}_Original_class '{class_name}' saved successfully.")
            image_tensor = transform_norm(torch.tensor(image_np).permute(2, 0, 1)).unsqueeze(0).to(device)

            explanation = explain_instance(image_np, model_wrapper)

            temp, mask = explanation.get_image_and_mask(explanation.top_labels[0], positive_only=True, num_features=5, hide_rest=True)
            overlay = mark_boundaries(temp / 2 + 0.5, mask)
            overlay = np.clip(overlay, 0, 1)

            plt.imsave(f'Fold_{fold+1}_Lime_{class_name}.jpg', overlay)
            print(f"Fold_{fold+1}_Lime_class '{class_name}' saved successfully.")

        ################################################
        # LIME - end
        ################################################

        


        ################################################
        # Get Decoder Output for specific images - start
        ################################################
        decOut = DecOut(model)
        for image_file in image_files:
            image_path = os.path.join(test_folder, image_file)
            image = Image.open(image_path).convert("RGB")  # Open image

            # Apply transformations
            image_tensor = transform(image).unsqueeze(0).to(device)
            decOut.get_dec_out(image_tensor, image_file, fold)
        ################################################
        # Get Decoder Output for specific images - end
        ################################################


        ################################################
        # ScoreCam function Call - start
        ################################################
        for image_file in image_files:
            image_path = os.path.join(test_folder, image_file)

            if image_file.startswith("Original_"):
                class_name = image_file.replace("Original_", "")  # Remove only the prefix
            else:
                class_name = image_file  # Keep as is if no "Original_" prefix
            class_name = os.path.splitext(class_name)[0]

            # Ensure the extracted class name matches training labels
            if class_name in class_to_idx:
                class_label = class_to_idx[class_name]  # Get the correct label
            else:
                print(f"Warning: {class_name} not found in training dataset classes.")
                continue  # Skip if class not found

            image = Image.open(image_path).convert("RGB")  # Open image

            # Apply transformations
            image_tensor = transform(image)

            # Convert tensor to NumPy (CHW -> HWC) and denormalize
            input_image = image_tensor.detach().cpu().numpy().transpose((1, 2, 0))  # Shape: (H, W, C)
            input_image_display = (input_image * 0.5) + 0.5  # Reverse normalization
            input_image_display = np.clip(input_image_display, 0, 1)  # Ensure values in [0,1]

            # Save original image
            plt.imsave(f'{OUTPUT_DIR}/ScoreCAM/Fold_{fold+1}_SCAM_Original_{image_file}', input_image_display)
            print(f"{OUTPUT_DIR}/ScoreCAM/Fold_{fold+1}_SCAM_Original_{image_file} saved successfully.")

            # Convert to tensor and move to device
            input_tensor = torch.tensor(input_image).permute(2, 0, 1).float().unsqueeze(0).to(device)

            # Apply ScoreCAM
            score_cam = ScoreCam(model, target_layer="layer4")
            cam = score_cam.generate_cam(input_tensor, class_label)

            # Resize CAM to match the input image size (256x256)
            cam_resized = cv2.resize(cam, (input_image.shape[1], input_image.shape[0]))

            # Convert CAM to heatmap using OpenCV
            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)

            # Convert input image to uint8 format
            input_image_uint8 = np.uint8(255 * input_image_display)

            # Overlay heatmap on the original image
            overlayed_image = cv2.addWeighted(input_image_uint8, 0.6, heatmap, 0.4, 0)

            # Save the overlayed image
            cv2.imwrite(f'{OUTPUT_DIR}/ScoreCAM/Fold_{fold+1}_scorecam_overlay_{image_file}', overlayed_image)
            print(f"{OUTPUT_DIR}/ScoreCAM/Fold_{fold+1}_ScoreCAM overlay applied and saved as scorecam_overlay_{image_file}")
        ################################################
        # ScoreCam function Call - end
        ################################################


        ################################################
        # GradCam function Call - start
        ################################################
            #sample_image, sample_label = valid_dataset[0]
            #save_path = "GradCam_PT_Embrapa_SWT2_RGB_NO_Albumentation.jpg"

        for image_file in image_files:
            image_path = os.path.join(test_folder, image_file)

            if image_file.startswith("Original_"):
                class_name = image_file.replace("Original_", "")  # Remove only the prefix
            else:
                class_name = image_file  # Keep as is if no "Original_" prefix
            class_name = os.path.splitext(class_name)[0]

            # Ensure the extracted class name matches training labels
            if class_name in class_to_idx:
                class_label = class_to_idx[class_name]  # Get the correct label
            else:
                print(f"Warning: {class_name} not found in training dataset classes.")
                continue  # Skip if class not found

            image = Image.open(image_path).convert("RGB")  # Open image

            # Apply transformations
            image_tensor = transform(image)

            visualize_gradcam_and_save(model, image_tensor, model.resnet.resnet18.layer4[-1], f"Fold_{fold+1}_GradCam_'{class_name}'.jpg")
            print(f"Fold_{fold+1}_GradCam_class '{class_name}' saved successfully.")
        print(f"Fold_{fold+1}_GradCam images saved successfully.")
        ################################################
        # GradCam function Call - end
        ################################################


        ################################################
        # tSNE - start
        ################################################
        def extract_features(model, dataloader):
            features = []
            labels = []
            model.eval()  
            with torch.no_grad():
                for images, target in dataloader:
                    images = images.to(device)
                    _, outputs = model(images)
                    features.append(outputs.cpu().numpy())
                    labels.append(target.cpu().numpy())
            return np.concatenate(features), np.concatenate(labels)

        # Assuming 'testloader' is your DataLoader for test data
        test_features, test_labels = extract_features(model, valid_loader)

        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42)
        tsne_features = tsne.fit_transform(test_features)

        # Visualize and save as an image
        plt.figure(figsize=(10, 8))
        for label in np.unique(test_labels):
            if num_classes<=5:
                plt.scatter(tsne_features[test_labels == label, 0], tsne_features[test_labels == label, 1], label=classes[label])
            else:
                plt.scatter(tsne_features[test_labels == label, 0], tsne_features[test_labels == label, 1])
        plt.legend()
        plt.title(f'Fold_{fold+1}_t-SNE Visualization')
        plt.savefig(f'Fold_{fold+1}_tsne_PT_{DATASET_NAME}_SWT2_Level1_RGB_NO_Albumentation.jpg')  # Save the plot as an image
        print(f"Fold_{fold+1}_TSNE image saved successfully.")
        plt.show()
        ################################################
        # tSNE - end
        ################################################

    print("\nK-Fold Cross-Validation Completed!")
