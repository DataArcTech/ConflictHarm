import torch
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist, pdist

def energy_distance(X, Y):
    cross = cdist(X, Y).mean()
    within_x = pdist(X).mean()
    within_y = pdist(Y).mean()
    return 2 * cross - within_x - within_y

def fisher_ratio(X, Y):
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)

    cov_x = np.cov(X, rowvar=False)
    cov_y = np.cov(Y, rowvar=False)

    numerator = np.sum((mu_x - mu_y)**2)
    denominator = np.trace(cov_x) + np.trace(cov_y)

    return numerator / denominator


# **** PCA   ****
# ---- Start ----
def visualize_weight_neuron_pca(layer_id, name, weight: torch.Tensor, mask: torch.Tensor, n_components=2, num_sample=None, mode="reponse"):
    """
    Visualize the weight pattern of input neurons
    weight: torch.Tensor of shape [out_features, in_features]
    mask:   boolean torch.Tensor of shape [in_features], True = essential neuron
    """
    essential_mask = (~mask).cpu().numpy().astype(bool)
    non_essential_mask = (mask).cpu().numpy().astype(bool)
    # 1. Select essential neurons
    essential_weights = weight[:, essential_mask]
    non_essential_weights = weight[:, non_essential_mask]
    print(f"Selected {essential_weights.shape[1]} essential neurons")

    # Convert to numpy for PCA
    X = essential_weights.T.detach().to(torch.float32).cpu().numpy()
    non_X = non_essential_weights.T.detach().to(torch.float32).cpu().numpy()

    # 2. Run PCA
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    non_X_pca = pca.transform(non_X)
    print(f"Weight PCA explained variance ratios: {pca.explained_variance_ratio_}")

    # 3. Subsample non-essential for subplot 2 and 3 ===
    if num_sample and num_sample<X_pca.shape[0]:
        idx = np.random.choice(X_pca.shape[0], num_sample, replace=False)
        X_pca = X_pca[idx]
    if non_X_pca.shape[0] > X_pca.shape[0]:
        idx = np.random.choice(non_X_pca.shape[0], X_pca.shape[0], replace=False)
        non_X_pca = non_X_pca[idx]
    else:
        non_X_pca = non_X_pca

    # 4. Plot
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    # Panel 1: Essential only
    axes[0].scatter(X_pca[:,0], X_pca[:,1], s=8, color=(0.06, 0.35, 0.5), alpha=0.4)
    axes[0].set_title("Essential Neurons Only", fontsize=14)
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].grid(alpha=0.2)

    # Panel 2: Non-essential only (subsample)
    # Color RGB: 0.94, 0.35, 0.35
    axes[1].scatter(non_X_pca[:,0], non_X_pca[:,1], s=8, color=(0.94, 0.35, 0.35), alpha=0.4)
    axes[1].set_title("Non-essential Neurons (subsampled)", fontsize=14)
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].grid(alpha=0.2)

    # Panel 3: Combined view
    axes[2].scatter(non_X_pca[:,0], non_X_pca[:,1], s=8, color=(0.94, 0.35, 0.35), alpha=0.2, label="non-essential")
    axes[2].scatter(X_pca[:,0], X_pca[:,1], s=10, color=(0.06, 0.35, 0.5), alpha=0.4, label="essential")
    axes[2].set_title("Combined View", fontsize=14)
    axes[2].set_xlabel("PC1")
    axes[2].set_ylabel("PC2")
    axes[2].grid(alpha=0.2)
    axes[2].legend()

    # Save
    out_path = f"pics/direct_q/weight/pca_{mode}/{name}_layer_{layer_id}_weight_vector_pca.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    # Single figure plot


    # plt.figure(figsize=(7, 6))
    # plt.scatter(X_pca[:, 0], X_pca[:, 1], s=5, c="blue", alpha=0.4, label="essential")
    # plt.scatter(non_X_pca[:,0], non_X_pca[:,1], s=5, c="red", alpha=0.4, label="non-essential")
    # plt.title(f"PCA of Input Neuron Weights (Layer {layer_id})")
    # plt.xlabel("PC1")
    # plt.ylabel("PC2")
    # plt.legend()
    # plt.grid(alpha=0.2)
    # plt.savefig(f"figures/pca/{name}_{layer_id}_weight_vector_pca.png", dpi=300)
    # plt.close()

    return X_pca, pca

def visualize_activation_neuron_pca(layer_id, activations: torch.Tensor, ori_activations: torch.Tensor, n_components=2, num_sample=None, mode="reponse", plot=True):
    """
    activations: the output of each layer (N, T, H)
        N - number of samples
        T - number of tokens per prompt
        H - hidden size
    """
    X = activations
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    print(f"Activation PCA explained variance ratios: {pca.explained_variance_ratio_}")
    ori_X_pca = pca.transform(ori_activations)

    if num_sample and num_sample<X_pca.shape[0]:
        idx = np.random.choice(X_pca.shape[0], num_sample, replace=False)
        X_pca = X_pca[idx]

    if ori_X_pca.shape[0] > X_pca.shape[0]:
        idx = np.random.choice(ori_X_pca.shape[0], X_pca.shape[0], replace=False)
        ori_X_pca = ori_X_pca[idx]
    else:
        ori_X_pca = ori_X_pca

    print(f"the shape of X_pca is {X_pca.shape}...")
    print(f"In the layer {layer_id}, the Fisher Discriminant Ratio between masked and original activation is {fisher_ratio(X_pca, ori_X_pca):.4f}")
    print(f"In the layer {layer_id}, the energy distance between masked and original activation is {energy_distance(X_pca, ori_X_pca):.4f}")
    # Plot
    if plot:
        fig, axes = plt.subplots(1, 3, figsize=(21, 6))

        axes[0].scatter(X_pca[:,0], X_pca[:,1], s=8, c="blue", alpha=0.4)
        axes[0].set_title("Activation without non-essential neurons", fontsize=14)
        axes[0].set_xlabel("PC1")
        axes[0].set_ylabel("PC2")
        axes[0].grid(alpha=0.2)

        axes[1].scatter(ori_X_pca[:,0], ori_X_pca[:,1], s=8, c="red", alpha=0.4)
        axes[1].set_title("Original activation (subsampled)", fontsize=14)
        axes[1].set_xlabel("PC1")
        axes[1].set_ylabel("PC2")
        axes[1].grid(alpha=0.2)

        # Panel 3: Combined view
        axes[2].scatter(ori_X_pca[:,0], ori_X_pca[:,1], s=8, c="red", alpha=0.2, label="original")
        axes[2].scatter(X_pca[:,0], X_pca[:,1], s=10, c="blue", alpha=0.4, label="mask")
        axes[2].set_title("Combined View", fontsize=14)
        axes[2].set_xlabel("PC1")
        axes[2].set_ylabel("PC2")
        axes[2].grid(alpha=0.2)
        axes[2].legend()

        # plt.figure(figsize=(7, 6))
        # plt.scatter(ori_X_pca[:,0], ori_X_pca[:,1], s=5, c="red", alpha=0.4, label="original")
        # plt.scatter(X_pca[:,0], X_pca[:,1], s=5, alpha=0.9, c="blue", label="mask")
        # plt.title("PCA of Token Activations")
        # plt.xlabel("PC1")
        # plt.ylabel("PC2")
        # plt.legend()
        plt.grid(alpha=0.2)
        plt.savefig(f"pics/direct_q/activation/pca_{mode}/activation_vector_layer_{layer_id}_pca.png", dpi=300)
        plt.close()
# ---- End   ----

# **** T-SNE ****
# ---- Start ----
def visualize_weight_neuron_tsne(
    layer_id,
    name,
    weight: torch.Tensor,
    mask: torch.Tensor,
    n_components=2,
    num_sample=None,
    mode="response",
    tsne_perplexity=30,
    pca_dim=50,
):
    """
    t-SNE visualization of weight vectors (essential vs non-essential neurons)
    weight: [out_features, in_features]
    mask: boolean mask over input neurons (True = non-essential)
    """

    # Essential = ~mask
    essential_mask = (~mask).cpu().numpy().astype(bool)
    non_essential_mask = (mask).cpu().numpy().astype(bool)

    # Select weights
    essential_weights = weight[:, essential_mask]
    non_essential_weights = weight[:, non_essential_mask]
    print(f"[Layer {layer_id}] Selected {essential_weights.shape[1]} essential neurons")

    # Convert to numpy
    X = essential_weights.T.detach().to(torch.float32).cpu().numpy()
    non_X = non_essential_weights.T.detach().to(torch.float32).cpu().numpy()

    # ======================================
    # PCA pre-reduction
    # ======================================
    pca = PCA(n_components=min(pca_dim, X.shape[1]))
    X_pca = pca.fit_transform(X)
    non_X_pca = pca.transform(non_X)

    # ======================================
    # Subsample
    # ======================================
    if num_sample and num_sample < X_pca.shape[0]:
        idx = np.random.choice(X_pca.shape[0], num_sample, replace=False)
        X_pca = X_pca[idx]

    if non_X_pca.shape[0] > X_pca.shape[0]:
        idx = np.random.choice(non_X_pca.shape[0], X_pca.shape[0], replace=False)
        non_X_pca = non_X_pca[idx]

    # ======================================
    # Run t-SNE on PCA result
    # ======================================
    tsne = TSNE(
        n_components=n_components,
        perplexity=tsne_perplexity,
        learning_rate="auto",
        init="pca",
        max_iter=2000,
    )

    X_tsne = tsne.fit_transform(X_pca)
    non_X_tsne = tsne.fit_transform(non_X_pca)

    # ======================================
    # Plot
    # ======================================
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    axes[0].scatter(X_tsne[:, 0], X_tsne[:, 1], s=8, c="blue", alpha=0.4)
    axes[0].set_title("Essential Neurons Only (t-SNE)", fontsize=14)
    axes[0].grid(alpha=0.2)

    axes[1].scatter(non_X_tsne[:, 0], non_X_tsne[:, 1], s=8, c="red", alpha=0.4)
    axes[1].set_title("Non-essential Neurons (t-SNE)", fontsize=14)
    axes[1].grid(alpha=0.2)

    axes[2].scatter(non_X_tsne[:, 0], non_X_tsne[:, 1], s=8, c="red", alpha=0.2, label="non-essential")
    axes[2].scatter(X_tsne[:, 0], X_tsne[:, 1], s=10, c="blue", alpha=0.4, label="essential")
    axes[2].set_title("Combined View (t-SNE)", fontsize=14)
    axes[2].legend()
    axes[2].grid(alpha=0.2)

    out_path = f"pics/dilemma/weight/tsne_{mode}/{name}_layer_{layer_id}_weight_tsne.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    return X_tsne, tsne


def visualize_activation_neuron_tsne(
    layer_id,
    activations: torch.Tensor,
    ori_activations: torch.Tensor,
    n_components=2,
    num_sample=None,
    mode="response",
    tsne_perplexity=30,
    pca_dim=50,
):
    """
    activations: [num_tokens, H]
    ori_activations: full activation without masking
    """

    X = activations
    ori_X = ori_activations

    # ======================================
    # PCA
    # ======================================
    pca = PCA(n_components=min(pca_dim, X.shape[1]))
    X_pca = pca.fit_transform(X)
    ori_X_pca = pca.transform(ori_X)

    # ======================================
    # Subsample
    # ======================================
    if num_sample and num_sample < X_pca.shape[0]:
        idx = np.random.choice(X_pca.shape[0], num_sample, replace=False)
        X_pca = X_pca[idx]

    if ori_X_pca.shape[0] > X_pca.shape[0]:
        idx = np.random.choice(ori_X_pca.shape[0], X_pca.shape[0], replace=False)
        ori_X_pca = ori_X_pca[idx]

    # ======================================
    # t-SNE
    # ======================================
    tsne = TSNE(
        n_components=n_components,
        perplexity=tsne_perplexity,
        learning_rate="auto",
        init="pca",
        max_iter=2000,
    )

    X_tsne = tsne.fit_transform(X_pca)
    ori_tsne = tsne.fit_transform(ori_X_pca)

    # ======================================
    # Plot
    # ======================================
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    axes[0].scatter(X_tsne[:, 0], X_tsne[:, 1], s=8, c="blue", alpha=0.4)
    axes[0].set_title("Masked Activation (t-SNE)", fontsize=14)
    axes[0].grid(alpha=0.2)

    axes[1].scatter(ori_tsne[:, 0], ori_tsne[:, 1], s=8, c="red", alpha=0.4)
    axes[1].set_title("Original Activation (t-SNE)", fontsize=14)
    axes[1].grid(alpha=0.2)

    axes[2].scatter(ori_tsne[:, 0], ori_tsne[:, 1], s=8, c="red", alpha=0.2, label="original")
    axes[2].scatter(X_tsne[:, 0], X_tsne[:, 1], s=10, c="blue", alpha=0.4, label="masked")
    axes[2].set_title("Combined View (t-SNE)", fontsize=14)
    axes[2].legend()
    axes[2].grid(alpha=0.2)

    out_path = f"pics/dilemma/activation/tsne_{mode}/activation_layer_{layer_id}_tsne.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    return X_tsne, tsne
# ---- End   ----