#
# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Albin Vernhes <albin.vernhes@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only
#
from gettext import find
from matplotlib.font_manager import weight_dict
from mim import train
from regex import P
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import math
from dinov2.train.train import do_train, is_debugging, sanitize_config, remove_fsdp_layers
import wandb
from dinov2.data import (
    make_dataset,
)
import sys
from dinov2.train.ssl_meta_arch import SSLMetaArch
from dinov2.utils.config import get_cfg_from_file, apply_scaling_rules_to_cfg, default_setup
from itertools import cycle
import os


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = "cuda" if torch.cuda.is_available() else "cpu"


# Define the HeadModule class
class HeadModule(nn.Module):
    def __init__(self, in_features, out_features):
        super(HeadModule, self).__init__()
        self.fc1 = nn.Linear(in_features, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, out_features)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


import timm
from timm.layers import SwiGLUPacked


def find_max_batch_size(model, input_size, maximum=math.inf):
    batch_size = 1.0

    model = model.eval()
    while True:
        try:
            batch_size = math.ceil(1.1 * batch_size)
            inputs = torch.randn(batch_size, *input_size).to(device)

            cls_token, patch_token = model(inputs)

        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"OOM error at batch size: {batch_size}")
                break
            else:
                raise e
        if batch_size > maximum:
            return int(maximum)
    print(f"Batch size selected: {int(batch_size // 1.2)}")
    return int(batch_size // 1.2)


from tqdm import tqdm


import os
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


def compute_embeddings(model, train_dataset, test_dataset, val_dataset, cfg):
    # Define paths for the embeddings
    if cfg.cls_mean:
        embedding_train_path = os.path.join(cfg.train.output_dir, experience_name, "patch_embedding_train_dataset.pth")
        embedding_val_path = os.path.join(cfg.train.output_dir, experience_name, "patch_embedding_val_dataset.pth")
        embedding_test_path = os.path.join(cfg.train.output_dir, experience_name, "patch_embedding_test_dataset.pth")
    else:
        embedding_train_path = os.path.join(cfg.train.output_dir, experience_name, "embedding_train_dataset.pth")
        embedding_val_path = os.path.join(cfg.train.output_dir, experience_name, "embedding_val_dataset.pth")
        embedding_test_path = os.path.join(cfg.train.output_dir, experience_name, "embedding_test_dataset.pth")

    batch_size = 512

    # Function to compute and save embeddings
    def compute_and_save_embeddings(dataset, loader, embedding_path, desc):
        embeddings = []
        labels = []
        model.eval()

        with torch.no_grad():
            for data, label, *rest in tqdm(loader, desc=desc):
                data = data.to(device)
                if cfg.cls_mean:
                    cls_token, patch_token = model(data,patch_token= True)
                    cls_token = torch.cat([cls_token, patch_token.mean(1)], dim=-1)
                else:
                    cls_token = model(data)
                embeddings.append(cls_token.cpu())
                labels.append(label.squeeze())

        embeddings = torch.vstack(embeddings)
        labels = torch.cat(labels)
        dataset = TensorDataset(embeddings, labels)
        os.makedirs(os.path.dirname(embedding_path), exist_ok=True)
        torch.save(dataset, embedding_path)
        print(f"Embeddings saved successfully at {embedding_path}")
        return dataset

    # Check and compute embeddings for the validation dataset
    if os.path.exists(embedding_val_path):
        val_dataset = torch.load(embedding_val_path)
        print("Validation embeddings loaded successfully!")
    else:
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8)
        val_dataset = compute_and_save_embeddings(
            val_dataset, val_loader, embedding_val_path, "Computing val embeddings"
        )
    # Check and compute embeddings for the training dataset
    if os.path.exists(embedding_test_path):
        test_dataset = torch.load(embedding_test_path)
        print("Test embeddings loaded successfully!")
    else:
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=8)
        test_dataset = compute_and_save_embeddings(
            test_dataset, test_loader, embedding_test_path, "Computing test embeddings"
        )

    # Check and compute embeddings for the training dataset
    if os.path.exists(embedding_train_path):
        train_dataset = torch.load(embedding_train_path)
        print("Training embeddings loaded successfully!")
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8)
        train_dataset = compute_and_save_embeddings(
            train_dataset, train_loader, embedding_train_path, "Computing train embeddings"
        )

    return train_dataset, test_dataset, val_dataset


from copy import deepcopy

import numpy as np
def train_linear_classifier(train_dataset, test_dataset,  val_dataset=None,input_dim=1, output_dim=1, num_iterations=12500,device="cpu",classes=None):
    """
    Trains a linear classifier on the frozen embeddings generated by a model.

    Args:
    - train_dataset (TensorDataset): Training dataset with embeddings and labels.
    - val_dataset (TensorDataset): Validation dataset with embeddings and labels.
    - test_dataset (TensorDataset): Test dataset with embeddings and labels.
    - input_dim (int): Dimensionality of the frozen embeddings (input to the linear classifier).
    - num_classes (int): Number of classes for classification.
    - num_iterations (int): Number of iterations to train the classifier.
    - device (str): Device to run the model on (e.g., 'cuda' or 'cpu').

    Returns:
    - accuracy (float): Accuracy on the validation set after training.
    - model (nn.Module): Trained linear classifier model.
    - confusion_matrix (ndarray): Confusion matrix of the best model on the test set.
    """

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    if val_dataset:
        val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    infinite_train_loader = cycle(train_loader)

    # Initialize the model, loss function, optimizer, and scheduler
    model = HeadModule(input_dim, output_dim).to(device)  # Output dimension is 1 for binary classification
    if output_dim == 1:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()
        
    optimizer = optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_iterations)

    # Training loop
    best_val_loss = float("inf")
    torch.cuda.empty_cache()
    best_accuracy = 0.0
    best_test_loss = float('inf')
    best_conf_matrix = None
    test = 0
    for iteration in range(num_iterations):
        model.train()
        embeddings, labels = next(infinite_train_loader)
        embeddings, labels = embeddings.to(device), labels.to(device)

        # Zero the parameter gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(embeddings)

        if output_dim == 1:
            loss = criterion(outputs.squeeze(), labels.float())  # BCE requires float labels
        else:
            loss = criterion(outputs, labels.long())  # CrossEntropy requires integer class labels

        # Backward pass and optimization
        loss.backward()
        optimizer.step()

        # Update the learning rate
        scheduler.step()

        # Validate the model every 500 iterations
        if iteration == test:
            test = int(50 + test*1.05)
            total = 0
            correct = 0
            test_loss = 0.0

            all_labels = []
            all_predictions = []
            with torch.no_grad():
                for embeddings, labels in test_loader:
                    embeddings, labels = embeddings.to(device), labels.to(device).squeeze()
                    outputs = model(embeddings)

                    if output_dim == 1:
                        loss = criterion(outputs.squeeze(), labels.float())  # BCE requires float labels
                    else:
                        loss = criterion(outputs, labels.long())  # CrossEntropy requires integer class labels

                    test_loss += loss.item()

                    if output_dim == 1:
                        predicted = torch.sigmoid(outputs).round().squeeze()
                    else:
                        predicted = torch.argmax(outputs, dim=1)

                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()

                    # Accumulate labels and predictions
                    all_labels.extend(labels.cpu().numpy())
                    all_predictions.extend(predicted.cpu().numpy())

            # Calculate average test loss and accuracy
            test_loss /= len(test_loader)
            accuracy = 100.0 * correct / total

            # Convert to NumPy arrays
            all_labels = np.array(all_labels)
            all_predictions = np.array(all_predictions)

            # Calculate confusion matrix
            # Save the best model checkpoint
            if best_accuracy < accuracy:
                best_test_loss = test_loss
                print("Saving the best model checkpoint")
                best_model_state = deepcopy(model.state_dict())
                best_accuracy = accuracy
                best_conf_matrix = confusion_matrix(all_labels, all_predictions,labels=range(output_dim))
            # Update best accuracy and confusion matrix
            print(f"Test Loss: {test_loss} Test Accuracy: {accuracy} Best Loss: {best_test_loss} Best Accuracy: {best_accuracy}%")


    print("Training completed.")

    # Load the best model checkpoint
    model.load_state_dict(best_model_state)
    if val_dataset:
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        all_val_labels = []
        all_val_predictions = []
        with torch.no_grad():
            for embeddings, labels in val_loader:
                embeddings = embeddings.to(device)
                labels = labels.to(device)
                outputs = model(embeddings)
                loss = criterion(outputs.squeeze(), labels.float())
                val_loss += loss.item()
                predicted = torch.sigmoid(outputs).round().squeeze()
                total_val += labels.size(0)
                correct_val += predicted.eq(labels.float()).sum().item()
                all_val_labels.extend(labels.cpu().numpy())
                all_val_predictions.extend(predicted.cpu().numpy())

            val_loss /= len(val_loader)
            val_accuracy = 100.0 * correct_val / total_val

            # Save the best confusion matrix for validation
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                best_conf_matrix = confusion_matrix(all_val_labels, all_val_predictions,labels=classes)

    return best_conf_matrix, best_accuracy, model


from peft import LoraModel
from sklearn.metrics import confusion_matrix

if __name__ == "__main__":
    # Load the pre-trained model
    if len(sys.argv) >= 3:
        experience_name = sys.argv[2]
        config_file = sys.argv[1]
    elif len(sys.argv) >= 2:
        experience_name = sys.argv[1]
        config_file = sys.argv[1]
    else:
        experience_name = "ssl_default"
        config_file = "ssl_default_config"

    print(f"Using config file: {config_file}")
    print(f"Using experience name: {experience_name}")

    cfg = get_cfg_from_file(config_file)

    # Sanitize the configuration object
    sanitized_cfg = sanitize_config(cfg)
    ssl_dataset, train_dataset, test_dataset, validation_dataset = make_dataset(
        cfg=cfg,
        supervised=True,
    )
    # Check if wandb logging is enabled in the config and not launched by pydebug
    if cfg.wandb and not is_debugging():
        # Initialize wandb with the sanitized configuration and set the run name
        wandb.init(project="dinov2_extended_pre-training", config=sanitized_cfg, name=experience_name)
    # List all items in the directory
    model_dir = os.path.join(cfg.train.output_dir, experience_name)

    if os.path.exists(model_dir) and any(os.path.join(model_dir, d) for d in os.listdir(model_dir) if d.endswith(".pth") and "epoch" in d):

        latest_model = max(
            [os.path.join(model_dir, d) for d in os.listdir(model_dir) if d.endswith(".pth") and "epoch" in d],
            key=os.path.getmtime,
        )
        print(f"Loading the latest model: {latest_model}")
        model = torch.load(latest_model)
    else:
        default_setup()
        apply_scaling_rules_to_cfg(cfg)
        model = SSLMetaArch(cfg).to(torch.device("cuda"))
        if not cfg.skip_extended_pre_training:
            model = do_train(cfg, model, experience_name, ssl_dataset)
        else:
            model = model.student.backbone.module

    model.eval()

    # Train the linear classifier

    train_dataset, test_dataset, validation_dataset = compute_embeddings(
        model, train_dataset, test_dataset, validation_dataset, cfg
    )
    input_dim = cfg.train.embed_dim * 2 if cfg.cls_mean else cfg.train.embed_dim
    # Train and evaluate different classifiers
    f1_fcnn, model = train_linear_classifier(train_dataset, validation_dataset, test_dataset, input_dim)
    print(f"F1 score after training the FCNN classifier: {f1_fcnn:.4f}")

    # Save the model
    model_save_path = os.path.join(cfg.train.output_dir, experience_name, "linear_classifier.pth")
    torch.save(model, model_save_path)
    print("Model saved successfully!")
