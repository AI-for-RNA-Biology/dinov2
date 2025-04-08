#!/usr/bin/env python
# coding: utf-8

# In[3]:

from dinov2.data.transforms import make_normalize_transform
import glob
import os

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import timm
from itertools import chain
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc
import os
import torch.nn.functional as F

from tqdm import tqdm
import json
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import LabelEncoder
from scipy.interpolate import interp1d
top_k = 12  # Define your k value
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_row_wise_ranking(matrix, descending=True):
    matrix = matrix.cpu()
    sorted_indices = torch.argsort(matrix, dim=1, descending=descending)
    ranks = torch.zeros_like(sorted_indices)
    ranks.scatter_(1, sorted_indices, torch.arange(matrix.shape[1]).expand_as(matrix))
    return ranks

def plot_metrics(positions, cosine_similarity, save_path):


    # Compute the binary true labels
    y_true_bin = positions.view(-1, 1) == positions.view(1, -1)
    y_true_bin.fill_diagonal_(0)
    roc_aucs = []
    tprs = []
    mean_fpr = np.linspace(0, 1, 100)  # Fixed FPR range
    # Compute ROC for each fold/sample
    for i in range(len(y_true_bin)):
        fpr, tpr, _ = roc_curve(y_true_bin[i].cpu().numpy(), cosine_similarity[i].cpu().numpy())
        roc_aucs.append(auc(fpr, tpr))
        # Interpolate TPR at fixed FPR points
        interp_tpr = interp1d(fpr, tpr, kind="linear", bounds_error=False, fill_value=0)(mean_fpr)
        tprs.append(interp_tpr)

    # Compute mean and std of TPRs


    mean_tpr = np.mean(tprs, axis=0)
    mean_auc = np.mean(roc_aucs)
    

    # Plot averaged ROC curve
    plt.plot(mean_fpr, mean_tpr, color='blue', label=f'Mean ROC (AUC = {mean_auc:.10f})', lw=2)

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")  # Diagonal line
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Average ROC Curve")
    plt.legend()
    roc_path = os.path.join(save_path, 'ROC_Curve.png')
    plt.savefig(roc_path)
    print(f'Saving ROC curve to {roc_path}')
    plt.close()
    # Compute row-wise rankings
    total_rank_indices = get_row_wise_ranking(cosine_similarity, descending=True) + 1
    same_patch_ranking = total_rank_indices[y_true_bin.cpu()]
    
    # Create a box plot for the top-k indices with log scale for y-axis
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=same_patch_ranking.cpu().numpy())
    plt.yscale('log')
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}'))
    plt.xlabel('Top-k indices')
    plt.ylabel('Log Index Value')
    plt.title('Box Plot of Top-k Indices (Log Scale)')
    
    # Save box plot
    box_plot_path = os.path.join(save_path, 'Box_Plot_TopK_Indices.png')
    plt.savefig(box_plot_path)
    print(f'Saving box plot to {box_plot_path}')
    plt.close()
    

def plism_metrics(model,save_path):

    model.eval()

    # Define a transform to preprocess the images
    preprocess = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        make_normalize_transform(),
    ])

    def load_image(image_path):
        image = Image.open(image_path).convert('RGB')
        return preprocess(image)




    # Directory containing the images
    base_dir = '/idiap/resource/database/PLISM/Smartphone_Images_Dataset/PLISM_sm'

    # Use glob to get all folders in the directory
    stain_dir = glob.glob(os.path.join(base_dir, '*'))

    # Use glob to get all folders in those directory
    device_dir = [glob.glob(os.path.join(stain, '*')) for stain in stain_dir]
    device_dir = list(chain(*device_dir))
    image_paths = [glob.glob(os.path.join(device, '*png')) for device in device_dir]
    image_paths = list(chain(*image_paths))

    # Dictionary to store embeddings by position


    embeddings_by_position = {}

    batch_size = 256
    num_batches = len(image_paths) // batch_size + (1 if len(image_paths) % batch_size != 0 else 0)
    embeddings = torch.zeros(len(image_paths), 1024)
    positions = []
    batch_embeddings = torch.zeros(batch_size, 1024)
    # Process images in batches
    for i in tqdm(range(num_batches)):
        batch_paths = image_paths[i * batch_size:(i + 1) * batch_size]
        batch_images = [load_image(image_path) for image_path in batch_paths]
        batch_tensors = torch.stack(batch_images).to(device)
    
        with torch.no_grad():
            batch_embeddings = model(batch_tensors)
            embeddings[i * batch_size:(i + 1) * batch_size] = batch_embeddings

        for j, image_path in enumerate(batch_paths):
            position = os.path.basename(image_path).split('.')[0]
            positions.append(position)
            if position not in embeddings_by_position:
                embeddings_by_position[position] = batch_embeddings[j].unsqueeze(0)
            else:
                embeddings_by_position[position] = torch.cat([embeddings_by_position[position], batch_embeddings[j].unsqueeze(0)], dim=0)
    label_encoder = LabelEncoder()
    embeddings = embeddings.to(device)
    positions = label_encoder.fit_transform(positions)
    positions = torch.tensor(positions, device=device) 


    total_cosine = len(positions) * top_k

    # Compute cosine similarity on GPU
    cosine_similarity = torch.matmul(
        F.normalize(embeddings, dim=1),
        F.normalize(embeddings, dim=1).T.contiguous()
    )
    cosine_similarity.fill_diagonal_(0)

    # Get top-k indices
    _,top_k_indices = torch.topk(cosine_similarity, top_k, dim=1)

    # Extract positions for top-k indices 
    topk_position_found = positions[top_k_indices]

    # Compute correct top-k matches 
    correct_top_k = torch.sum(topk_position_found == positions.view(-1, 1))


    accuracy = correct_top_k / total_cosine
    print(f'Top-{top_k} accuracy: {accuracy:.6f}')


    similarity_same_patches = 0
    average_similarity = cosine_similarity.mean() - 1 / len(embeddings)
    print(f'Average similarity: {average_similarity:.6f}')
    for position, torch_embeddings in embeddings_by_position.items():
        patches_cosine_similarity = torch.matmul(torch.nn.functional.normalize(torch_embeddings, dim=1),torch.nn.functional.normalize(torch_embeddings, dim=1).T)
        patches_cosine_similarity.fill_diagonal_(0)
        sum_similarity = patches_cosine_similarity.sum(dim=0).sum(dim=0)
        similarity_same_patche = sum_similarity / (patches_cosine_similarity.shape[0] * (patches_cosine_similarity.shape[0] - 1)) 
        similarity_same_patches += similarity_same_patche 
    average_similarity_patches = similarity_same_patches / len(embeddings_by_position)

    print(f'average similarity patches: {average_similarity_patches:.6f}')
    metrics = {
        'top-k accuracy': accuracy.item(),
        'average_similarity': average_similarity.item(),
        'average_similarity_patches': average_similarity_patches.item(),
    }

    path = os.path.join(save_path, 'PLISM.json')
    print(f'Saving metrics to {path}')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=4)
        
    plot_metrics(positions , cosine_similarity , save_path)



if __name__ == '__main__':
    model = timm.create_model(
                "hf-hub:MahmoodLab/uni",
                pretrained=True,
                init_values=1e-5,
                dynamic_img_size=True,
            ).to(device)
    plism_metrics(model, 'models/plism/uni_verifiacation')    