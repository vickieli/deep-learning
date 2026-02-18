import os
import requests
from zipfile import ZipFile,BadZipFile
from dataclasses import dataclass

import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from torchmetrics import MeanMetric
from torchmetrics.functional import f1_score
from torchvision import transforms as T
from torchvision.transforms import functional as F
from sklearn.model_selection import train_test_split
import torchvision.models as models
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import pandas as pd
from tqdm import tqdm
from PIL import Image

bold = f"\033[1m"
reset = f"\033[0m"
class KenyanFoodDataset(Dataset):
    """
    data
    """
    def __init__(self,data_root,transforms = None):
        self.data_root = data_root
        img_dir = os.path.join(data_root,"images")
        img_dir = os.path.join(data_root, "images")
        self.img_dir = img_dir
        self.transform=transforms

        csv_file = os.path.join(data_root,'train.csv')
        self.data = pd.read_csv(csv_file)
        classes = sorted(self.data["class"].unique())
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        self.idx_to_class = {i: cls_name for cls_name, i in self.class_to_idx.items()}

        num_classes = 13

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_id = str(self.data.iloc[idx]["id"])
        img_id = img_id+".jpg"
        label_name = self.data.iloc[idx]["class"]
        label = self.class_to_idx[label_name]
        img_path = os.path.join(self.img_dir, img_id)

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

def get_data(data_root,batch_size=32,num_workers=2):

    transforms = T.Compose([
        T.Resize((224,224)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(10),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406],std =[0.229,0.224,0.225])
    ])

    img_dir = os.path.join(data_root,"images")
    dataset = KenyanFoodDataset(img_dir,transforms=transforms)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset,val_dataset = random_split(dataset,[train_size,val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader
@dataclass(frozen=True)
class TrainingConfig:
    batch_size:     int=10
    epochs:         int = 50
    learning_rate:  float = 0.02
    fine_tune_start:    int =3
    log_interval:   int =5
    test_interval:  int=1
    device:         str="cuda"

@dataclass(frozen=True)
class DataConfig:
    data_root:  str = f"./images"
    num_workers:    int=2
    num_classes: int = 13
    img_width:  int = 224
    img_height: int = 224

#evaluation metric
def criterion(y_true,y_pred):
    accuracy = accuracy_score(y_true,y_pred)
    f1 = f1_score(y_true,y_pred)
    return accuracy,f1

#train and validation
def train(model,loader,optimizer,metrics,device):

    model.train()
    mean_metric = MeanMetric()

    total_loss, total_acc = 0,0
    for data, target in loader:
        data,target = data.to(device),target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = nn.CrossEntropyLoss(output,target)
        loss.backward()

        optimizer.step()
        preds = output.argmax(dim=1)
        total_loss +=loss.item()*data.size(0)
        total_acc+=(preds==target).sum().item()
    return total_loss / len(loader.dataset), total_acc / len(loader.dataset)
def evaluate(model,dataloader,device):
    model.eval()
    total_loss,total_acc = 0.0
    with torch.no_grad():
        for data,target in dataloader:
            data =data.to(device)
            target = target.to(device)
            out = model(data)
            p= out.argmax
#Model define your model in this section
def food_model(num_classes=13, model_name = "resnet18",pretrained = True):
    model = models.resnet18(pretrained=pretrained)
    for params in model.parameters():
        params.requires_grad=False
    in_feature = model.fc.in_features
    model.fc = nn.Linear(in_feature,num_classes)
    return model


#utils
def save_model(model,device,model_dir="models",model_file_name="food_classifire.pt"):
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    model_path=os.path.join(model_dir,model_file_name)
    #make sure your transfer the model to cpu.
    if device == "cpu":
        model.to("cpu")

    if device=="cuda":
        model.to("cuda")
    torch.save(model.state_dict(), model_path)
    return

def load_model(model, model_dir="models", model_file_name="food_classifire.pt", device=torch.device("cpu")):
    model_path = os.path.join(model_dir, model_file_name)

    # Load model parameters by using 'load_state_dict'.
    model.load_state_dict(torch.load(model_path, map_location=device))

    return model

#expriment
def prediction(model, device, batch_input):
    data = batch_input.to(device)

    with torch.no_grad():
        output = model(data)

    # Score to probability using softmax.
    prob = F.softmax(output, dim=1)

    # Get the max probability.
    pred_prob = prob.data.max(dim=1)[0]

    # Get the index of the max probability.
    pred_index = prob.data.max(dim=1)[1]

    return pred_index.cpu().numpy(), pred_prob.cpu().numpy()
def get_sample_prediction(model, data_root, img_size, mean, std):
    batch_size = 15

    if torch.cuda.is_available():
        device = "cuda"
        num_workers = 8
    else:
        device = "cpu"
        num_workers = 2

    # It is important to do model.eval() before prediction.
    model.eval()

    # Send model to cpu/cuda according to your system configuration.
    model.to(device)

    # Transformed data
    valid_dataset_trans = datasets.ImageFolder(root=data_root, transform=image_common_transform(img_size, mean, std))

    # Original image dataset
    valid_dataset = datasets.ImageFolder(root=data_root, transform=image_preprocess_transforms(img_size))

    data_len = valid_dataset.__len__()

    interval = int(data_len / batch_size)

    imgs = []
    inputs = []
    targets = []
    for i in range(batch_size):
        index = i * interval
        trans_input, target = valid_dataset_trans.__getitem__(index)
        img, _ = valid_dataset.__getitem__(index)

        imgs.append(img)
        inputs.append(trans_input)
        targets.append(target)

    inputs = torch.stack(inputs)

    cls, prob = prediction(model, device, batch_input=inputs)

    plt.style.use("default")
    plt.rcParams["figure.figsize"] = (15, 9)
    fig = plt.figure()

    for i, target in enumerate(targets):
        plt.subplot(3, 5, i + 1)
        img = transforms.functional.to_pil_image(imgs[i])
        plt.imshow(img)
        plt.gca().set_title(f"P:{valid_dataset.classes[cls[i]]}({prob[i]:.2}), T:{valid_dataset.classes[targets[i]]}")
    plt.show()

    return

def save_submission():
    trained_model = MyModel()
    state_dict = torch.load("cat_dog_panda_classifier.pt", map_location=training_config.device)
    batch_size = training_config.batch_size
    trained_model.load_state_dict(state_dict)

    img_size = (224, 224)
    mean = (0.4611, 0.4359, 0.3905)
    std = (0.2193, 0.2150, 0.2109)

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
            img_path = os.path.join(test_img_root,img_id)

            image = Image.open(img_path).convert("RGB")
            image = test_transform(image).unsqueeze(0).to(device)
            output = trained_model(image)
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
    return
#tensorboard log link

#kaggle profile link