import os
import time
from dataclasses import dataclass
from typing import List,Union,Tuple

import numpy as np
import pandas as pd
from sklearn.utils import shuffle
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim import lr_scheduler
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets,transforms

from torchmetrics import MeanMetric
from torchmetrics.classification import MulticlassAccuracy

from sklearn.metrics import confusion_matrix
import seaborn as sns
from PIL import Image


bold = "\033[1m"
end = "\033[0m"

plt.style.use('ggplot')
block_plot = False

def image_preprocess_transforms(img_size):
    preprocess=transforms.Compose(
        [transforms.Resize(img_size),
         transforms.ToTensor(),
         ]
    )

    return preprocess

def image_common_transform(img_size = (224,224),mean = (0.4611, 0.4359, 0.3905),std = (0.2193, 0.2150, 0.2109)):
    preprocess = image_preprocess_transforms(img_size)

    common_transforms = transforms.Compose(
        [preprocess,
         transforms.Normalize(mean,std),]
    )

    return common_transforms

def get_mean_std(data_root, img_size=(224,224),num_workers = 4):
    transform = image_preprocess_transforms(img_size=img_size)

    loader = data_loader(data_root,transform)

    batch_mean = torch.zeros(3)
    batch_mean_sqrd = torch.zeros(3)

    for batch_data,_ in loader:
        batch_mean +=batch_data.mean(dim = (0,2,3))
        batch_mean_sqrd += (batch_data**2).mean(dim=(0,2,3))

    mean = batch_mean/len(loader)

    var = (batch_mean_sqrd/len(loader))-mean**2

    std = var**0.5

    print("mean:    {},std:     {}".format(mean,std))

    return mean,std

def data_loader(data_root,transform,batch_size =16,shuffle= False,num_workers = 2):
    dataset = datasets.ImageFolder(root=data_root,transform=transform)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size = batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
    )
    return loader

def get_data(batch_size, data_root, img_size=(224,224),num_workers=4,data_augmentation=False):
    train_data_path = os.path.join(data_root, 'Train')
    mean, std = get_mean_std(data_root=train_data_path, img_size=img_size, num_workers=num_workers)

    common_transform = image_common_transform(img_size=img_size,mean = mean,std = std)
    #get train dataset
    if data_augmentation:
        train_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean.tolist(),std.tolist())]
        )
    else:
        train_transform = common_transform

    train_loader = data_loader(
        train_data_path,
        transform=train_transform,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers)

    # get validation dataset
    valid_data_path = os.path.join(data_root, 'Valid')

    valid_loader = data_loader(
        valid_data_path,
        transform=common_transform,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, valid_loader

#system configure
@dataclass
class SystemConfig:
    """
    Describes the common system setting needed for reproducible training
    """

    seed: int = 21  # Seed number to set the state of all random number generators
    cudnn_benchmark_enabled: bool = True  # Enable CuDNN benchmark for the sake of performance
    cudnn_deterministic: bool = True  # Make cudnn deterministic (reproducible training)

@dataclass
class TrainingConfig:
    """
    Describes configuration of the training process
    """

    num_classes: int = 3
    batch_size: int = 64
    img_size: Tuple = (224, 224)
    epochs_count: int = 100
    init_learning_rate: float = 0.0001  # Initial learning rate
    data_root: str = "./open-cv-py-torch-project-1-classification-round-2/dataset"

    num_workers: int = 2
    # device: str = "cpu"
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # For tensorboard logging and saving checkpoints
    save_model_name: str = "cat_dog_panda_classifier.pt"
    root_log_dir: str = os.path.join("Logs_Checkpoints", "Model_logs")
    root_checkpoint_dir: str = os.path.join("Logs_Checkpoints", "Model_checkpoints")

    # Current log and checkpoint directory.
    log_dir: str = "version_0"
    checkpoint_dir: str = "version_0"

def setup_system(system_config: SystemConfig) -> None:
    torch.manual_seed(system_config.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn_benchmark_enabled = system_config.cudnn_benchmark_enabled
        torch.backends.cudnn.deterministic = system_config.cudnn_deterministic

def train(
        train_config: TrainingConfig,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: torch.utils.data.DataLoader,
        epoch_idx: int,
        total_epochs: int,
) -> Tuple[float, float]:
    # Change model in training mode.
    model.train()

    acc_metric = MulticlassAccuracy(num_classes=train_config.num_classes, average="micro")
    mean_metric = MeanMetric()

    device = train_config.device

    status = f"Train:\t{bold}Epoch: {epoch_idx}/{total_epochs}{end}"

    prog_bar = tqdm(train_loader, bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}")

    prog_bar.set_description(status)

    for data, target in prog_bar:
        # Send data and target to appropriate device.
        data, target = data.to(device), target.to(device)

        # Reset parameters gradient to zero.
        optimizer.zero_grad()

        # Forward pass to the model.
        output = model(data)

        # Cross Entropy loss
        loss = F.cross_entropy(output, target)

        # Find gradients w.r.t training parameters.
        loss.backward()

        # Update parameters using gradients.
        optimizer.step()

        # Batch Loss.
        mean_metric(loss.item(), weight=data.shape[0])

        # # Get probability score using softmax.
        # prob = F.softmax(output, dim=1)

        # Get the index of the max probability.
        pred_idx = output.detach().argmax(dim=1)

        # Batch accuracy.
        acc_metric(pred_idx.cpu(), target.cpu())

        # Update progress bar description.
        step_status = status + f" Train Loss: {mean_metric.compute():.4f}, Train Acc: {acc_metric.compute():.4f}"
        prog_bar.set_description(step_status)

    epoch_loss = mean_metric.compute()
    epoch_acc = acc_metric.compute()

    prog_bar.close()

    return epoch_loss, epoch_acc

def validate(
    train_config: TrainingConfig,
    model: nn.Module,
    valid_loader: torch.utils.data.DataLoader,
    epoch_idx: int,
    total_epochs: int
) -> Tuple[float, float]:

    # Change model in evaluation mode.
    model.eval()

    acc_metric = MulticlassAccuracy(num_classes=train_config.num_classes, average="micro")
    mean_metric = MeanMetric()

    device = train_config.device

    status = f"Valid:\t{bold}Epoch: {epoch_idx}/{total_epochs}{end}"

    prog_bar = tqdm(valid_loader, bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}")

    prog_bar.set_description(status)

    for data, target in prog_bar:
        # Send data and target to appropriate device.
        data, target = data.to(device), target.to(device)

        # Get the model's predicted logits.
        with torch.no_grad():
            output = model(data)

        # Compute the CE-Loss.
        valid_loss = F.cross_entropy(output, target).item()

        # Batch validation loss.
        mean_metric(valid_loss, weight=data.shape[0])

        # # Convert model's logits to probability scores.
        # prob = F.softmax(output, dim=1)

        # Get the index of the max probability.
        pred_idx = output.detach().argmax(dim=1)

        # Batch accuracy.
        acc_metric(pred_idx.cpu(), target.cpu())

        # Update progress bar description.
        step_status = status + f" Valid Loss: {mean_metric.compute():.4f}, Valid Acc: {acc_metric.compute():.4f}"
        prog_bar.set_description(step_status)

    valid_loss = mean_metric.compute()
    valid_acc = acc_metric.compute()

    prog_bar.close()

    return valid_loss, valid_acc

def save_model(model, device, model_dir="models", model_file_name="cat_dog_panda_classifier.pt"):
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    model_path = os.path.join(model_dir, model_file_name)

    # Make sure you transfer the model to cpu.
    if device == "cuda":
        model.to("cpu")

    # Save the 'state_dict'
    torch.save(model.state_dict(), model_path)

    if device == "cuda":
        model.to("cuda")

    return

def load_model(model, model_dir="models", model_file_name="cat_dog_panda_classifier.pt", device=torch.device("cpu")):
    model_path = os.path.join(model_dir, model_file_name)

    # Load model parameters by using 'load_state_dict'.
    model.load_state_dict(torch.load(model_path, map_location=device))

    return model

def setup_log_directory(training_config=TrainingConfig()):
    """Tensorboard Log and Model checkpoint directory Setup"""

    if os.path.isdir(training_config.root_log_dir):
        # Get all folders numbers in the root_log_dir.
        folder_numbers = [int(folder.replace("version_", "")) for folder in os.listdir(training_config.root_log_dir)]

        # Find the latest version number present in the log_dir
        last_version_number = max(folder_numbers)

        # New version name
        version_name = f"version_{last_version_number + 1}"

    else:
        version_name = training_config.log_dir

    # Update the training config default directory.
    training_config.log_dir = os.path.join(training_config.root_log_dir, version_name)
    training_config.checkpoint_dir = os.path.join(training_config.root_checkpoint_dir, version_name)

    # Create new directory for saving new experiment version.
    os.makedirs(training_config.log_dir, exist_ok=True)
    os.makedirs(training_config.checkpoint_dir, exist_ok=True)

    print(f"Logging at: {training_config.log_dir}")
    print(f"Model Checkpoint at: {training_config.checkpoint_dir}")

    return training_config, version_name

def plot_loss_accuracy(
    train_loss,
    val_loss,
    train_acc,
    val_acc,
    colors,
    loss_legend_loc="upper center",
    acc_legend_loc="upper left",
    fig_size=(20, 10),
    sub_plot1=(1, 2, 1),
    sub_plot2=(1, 2, 2),
):
    plt.rcParams["figure.figsize"] = fig_size
    fig = plt.figure()
    plt.subplot(sub_plot1[0], sub_plot1[1], sub_plot1[2])

    for i in range(len(train_loss)):
        x_train = range(len(train_loss[i]))
        x_val = range(len(val_loss[i]))

        min_train_loss = min(train_loss[i])
        min_val_loss = min(val_loss[i])

        plt.plot(x_train, train_loss[i], linestyle="-", color=f"tab:{colors[i]}", label=f"TRAIN LOSS ({min_train_loss:.4})")
        plt.plot(x_val, val_loss[i], linestyle="--", color=f"tab:{colors[i]}", label=f"VALID LOSS ({min_val_loss:.4})")


    plt.xlabel("epoch no.")
    plt.ylabel("loss")
    plt.legend(loc=loss_legend_loc)
    plt.title("Training and Validation Loss")
    plt.subplot(sub_plot2[0], sub_plot2[1], sub_plot2[2])

    for i in range(len(train_acc)):
        x_train = range(len(train_acc[i]))
        x_val = range(len(val_acc[i]))

        max_train_acc = max(train_acc[i])
        max_val_acc = max(val_acc[i])

        plt.plot(
            x_train,
            train_acc[i],
            linestyle="-",
            color=f"tab:{colors[i]}",
            label=f"TRAIN ACC ({max_train_acc:.4})",
        )

        plt.plot(
            x_val,
            val_acc[i],
            linestyle="--",
            color=f"tab:{colors[i]}",
            label=f"VALID ACC ({max_val_acc:.4})",
        )


    plt.xlabel("epoch no.")
    plt.ylabel("accuracy")
    plt.legend(loc=acc_legend_loc)
    plt.title("Training and Validation Accuracy")
    fig.savefig("sample_loss_acc_plot.png")
    plt.show()

    return

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()

        #convolution layers
        self._body = nn.Sequential(
            # first convolution layer
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 112*112

            # second convolution layer
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 56*56

            # Third convolution layer
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 28*28

            # Forth convolution layer
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 14*14

            #fifth convolution layer
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
        )

        #Fully connected layers
        self._head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten(),
            nn.Linear(in_features=512, out_features=100),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(in_features=100, out_features=3),
        )

    def forward(self,x):
        #Apply feature extractor
        x = self._body(x)

        #Apply classification head
        x = self._head(x)

        return x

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

def display_confuse_matrix(model, data_root, img_size, mean, std, batch_size=16):
    if torch.cuda.is_available():
        device = "cuda"
        num_workers = 8
    else:
        device = "cpu"
        num_workers = 2

    model.eval()

    model.to(device)

    #load the data:
    valid_loader = data_loader(
        data_root,
        transform=image_common_transform(img_size, mean, std),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    all_targets=[]
    all_preds = []
    num_samples = len(valid_loader)
    with torch.no_grad():
        for data,target in valid_loader:
            data,target = data.to(device),target.to(device)
            output = model(data)
            probs = torch.softmax(output,1)
            preds = torch.argmax(probs,1)
            all_targets.extend(target.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    cm = confusion_matrix(all_targets, all_preds)
    print("the size of targets is len(targets):{0}".format(len(all_targets)))
    class_names = valid_loader.dataset.classes
    plt.style.use("default")
    plt.rcParams["figure.figsize"] = (8, 6)
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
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
def main(model, summary_writer, scheduler=None, system_config=SystemConfig(), training_config=TrainingConfig(),
         data_augmentation=True):
    # Setup system configuration.
    setup_system(system_config)

    # Initialize data loader
    train_loader, valid_loader = get_data(
        batch_size=training_config.batch_size,
        data_root=training_config.data_root,
        img_size=training_config.img_size,
        num_workers=training_config.num_workers,
        data_augmentation=data_augmentation,
    )

    # Number of epochs to train.
    NUM_EPOCHS = training_config.epochs_count

    # Set acceleration device.
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Send model to device (GPU/CPU)
    model.to(device)

    # Initialize Adam optimizer.
    #optimizer = optim.Adam(model.parameters(), lr=training_config.init_learning_rate)
    #optimizer = optim.SGD(model.parameters(), lr=training_config.init_learning_rate, momentum=0.9, weight_decay=1e-4)
    #scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    optimizer = optim.Adam(model.parameters(), lr=training_config.init_learning_rate)
    best_loss = torch.tensor(np.inf)

    # Epoch train & valid loss accumulator.
    epoch_train_loss = []
    epoch_valid_loss = []

    # Epoch train & valid accuracy accumulator.
    epoch_train_acc = []
    epoch_valid_acc = []

    # Trainig time measurement
    t_begin = time.time()

    best_acc = 0
    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train(training_config, model, optimizer, train_loader, epoch + 1, NUM_EPOCHS)
        val_loss, val_accuracy = validate(training_config, model, valid_loader, epoch + 1, NUM_EPOCHS)

        epoch_train_loss.append(train_loss)
        epoch_train_acc.append(train_acc)

        epoch_valid_loss.append(val_loss)
        epoch_valid_acc.append(val_accuracy)

        summary_writer.add_scalar("Loss/Train", train_loss, epoch)
        summary_writer.add_scalar("Accuracy/Train", train_acc, epoch)

        summary_writer.add_scalar("Loss/Validation", val_loss, epoch)
        summary_writer.add_scalar("Accuracy/Validation", val_accuracy, epoch)

        if val_loss < best_loss:
            best_loss = val_loss
        if best_acc < val_accuracy:
            best_acc = val_accuracy
            print(f"\nModel Improved... Saving Model ... The best acc is {best_acc}", end="")
            torch.save(model.state_dict(),
                       os.path.join(training_config.checkpoint_dir, training_config.save_model_name))
            print("Done.\n")

        print(f"{'=' * 72}\n")

    print(f"Total time: {(time.time() - t_begin):.2f}s, Best Loss: {best_loss:.3f}, Best Acc: {best_acc: .3f}")

    return epoch_train_loss, epoch_train_acc, epoch_valid_loss, epoch_valid_acc

if __name__=="__main__":
    training_config = TrainingConfig()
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
    valid_data_path = os.path.join(training_config.data_root, "Valid")
    display_confuse_matrix(trained_model, valid_data_path, img_size=training_config.img_size, mean=mean, std=std)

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




    """"""""""""""""""""""""""
    model = MyModel()
    print(model)

    training_config = TrainingConfig()

    # Model checkpoint log dir setup.
    training_config, current_version_name = setup_log_directory(training_config)


    # Tensorboard log dir setup.
    summary_writer = SummaryWriter(training_config.log_dir)

    # Train and Validate 先注释掉训练

    train_loss, train_acc, val_loss, val_acc = main(
        model,
        summary_writer=summary_writer,
        scheduler=None,
        system_config=SystemConfig(),
        training_config=training_config,
        data_augmentation=True,
    )


    plot_loss_accuracy(
        train_loss=[train_loss],
        val_loss=[val_loss],
        train_acc=[train_acc],
        val_acc=[val_acc],
        colors=["blue"],
        loss_legend_loc="upper center",
        acc_legend_loc="upper left",
    )

    trained_model = MyModel()
    
    trained_model = load_model(
        trained_model,
        model_dir=training_config.checkpoint_dir,
        model_file_name=training_config.save_model_name
    )

    train_data_path = os.path.join(training_config.data_root, "Train")
    valid_data_path = os.path.join(training_config.data_root, "Valid")

    mean, std = get_mean_std(train_data_path, img_size=training_config.img_size)

    get_sample_prediction(trained_model, valid_data_path, img_size=training_config.img_size, mean=mean, std=std)
    display_confuse_matrix(trained_model, valid_data_path, img_size=training_config.img_size, mean=mean, std=std)

    save_submission()
