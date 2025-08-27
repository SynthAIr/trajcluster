import os
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler
from traffic.core import Traffic

from trajcluster.models import load_model
from trajcluster.utils import (
    TrafficDataset, load_config, 
    get_geographic_extent, 
    plot_trajectories, 
    plot_trajectory_and_embedding_clusters, 
    plot_trajectory_and_embedding_with_representative)
import hdbscan

from argparse import ArgumentParser


def load_trajectory_data(dataset_file, data_cfg):
    """Load trajectory data from file."""
    dataset = TrafficDataset.from_file(
        dataset_file,
        features=data_cfg["features"],
        shape=data_cfg["data_shape"],
        scaler=MinMaxScaler(feature_range=(-1, 1)),
        info_params={
            "features": data_cfg["info_features"],
            "index": data_cfg["info_index"],
        },
    )
    trajectories = Traffic.from_file(dataset_file)
    return dataset, trajectories

def find_matching_combinations(trajectories_dir, model_save_dir):
    """Find combinations that have both trajectory files and model checkpoints."""
    trajectory_files = [f for f in os.listdir(trajectories_dir) if f.endswith('.pkl')]
    model_files = [f for f in os.listdir(model_save_dir) if f.endswith('.ckpt')]
    
    combinations = set(f.split('.')[0] for f in trajectory_files) & set(f.split('.')[0] for f in model_files)
    return combinations

def load_trained_model(config, dataset_params, checkpoint_path):
    """Load a trained model from checkpoint."""
    model = load_model(config, dataset_params, checkpoint_path)
    model.eval()
    return model

def reduce_dimensions(latent_vectors, n_components=2, random_state=42):
    """Apply PCA to reduce dimensionality of latent vectors."""
    pca = PCA(n_components=n_components, random_state=random_state)
    return pca.fit_transform(latent_vectors)

def apply_gmm_clustering(latent_pca, n_components=5, random_state=42):
    """Apply Gaussian Mixture Model clustering."""
    clusterer = GaussianMixture(n_components=n_components, random_state=random_state)
    labels = clusterer.fit_predict(latent_pca)
    return labels

def apply_hdbscan_clustering(latent_pca, min_cluster_size=20):
    """Apply HDBSCAN clustering."""
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    labels = clusterer.fit_predict(latent_pca)
    return labels

def extract_latent_representations(
    model: torch.nn.Module, data: torch.Tensor, batch_size: int = 256
) -> np.ndarray:
    """
    Extract latent representations from the trained model in batches.
    
    Parameters:
        model (torch.nn.Module): The trained model with encoder and latent space regularizer (lsr).
        data (torch.Tensor): Input data tensor.
        batch_size (int, optional): Batch size for processing. Defaults to 256.
    
    Returns:
        np.ndarray: Array of latent vectors.
    """
    num_samples = data.size(0)
    latent_vectors = []

    for start_idx in range(0, num_samples, batch_size):
        end_idx = start_idx + batch_size
        data_batch = data[start_idx:end_idx].to(model.device)

        with torch.no_grad():
            hidden = model.encoder(data_batch)
            latent_batch = model.lsr(hidden).rsample()

        latent_vectors.append(latent_batch.cpu().detach().numpy())

    return np.concatenate(latent_vectors, axis=0)


def select_representative_paths(latent_vectors: np.ndarray, cluster_labels: np.ndarray) -> dict:
    """
    For each cluster, select the trajectory whose original latent vector is closest to the cluster centroid.

    Parameters:
        latent_vectors (np.ndarray): Array of latent vectors, shape (n_samples, latent_dim).
        cluster_labels (np.ndarray): Array of cluster labels for each trajectory.
    
    Returns:
        dict: A dictionary mapping each cluster label to the index of the representative trajectory.
    """
    representative_indices = {}
    unique_labels = np.unique(cluster_labels)
    
    for label in unique_labels:
        # Get the indices for the current cluster
        indices = np.where(cluster_labels == label)[0]
        if len(indices) == 0:
            continue
        # Extract latent vectors for the current cluster
        cluster_latents = latent_vectors[indices]
        # Compute the centroid (mean latent vector) for the cluster
        centroid = cluster_latents.mean(axis=0)
        # Compute Euclidean distances to the centroid
        distances = np.linalg.norm(cluster_latents - centroid, axis=1)
        # Find the index within the cluster of the closest point
        min_idx_local = np.argmin(distances)
        # Map back to the original latent_vectors index
        representative_indices[label] = indices[min_idx_local]
    
    return representative_indices


def save_cluster_lists_and_representative_paths(trajectories, cluster_labels, representative_indices, save_path, combination):
    """
    For a given combination (e.g. "B737_D_17"), this function:
      1. Saves separate CSV files for each non-outlier cluster (route). Each file is named as
         <combination>_R<route_number>.csv and contains the flight IDs assigned to that cluster.
      2. Saves a CSV file for the excluded (outlier) flights, named <combination>_excluded.csv.
      3. Saves a CSV file mapping each route number to the representative (medoid) flight ID,
         named <combination>_representative_paths.csv.
    
    Parameters:
      trajectories: list-like of Flight objects. Each Flight is assumed to have an attribute `flight_id`.
      cluster_labels: array-like of integer cluster labels for each trajectory.
      representative_indices: dictionary mapping original cluster labels to the index (in trajectories)
                              of the representative trajectory.
      save_path: directory where the CSV files will be saved.
      combination: string representing the current ac_type/ad/rwy combination (e.g. "B737_D_17").
    
    Returns:
      A tuple containing:
        - label_to_route: dictionary mapping the original non-outlier cluster labels to sequential route numbers.
        - rep_info: dictionary mapping route numbers to the representative flight IDs.
    """
    # Extract flight IDs (assumes each trajectory object has an attribute flight_id)
    flight_ids = [traj.flight_id for traj in trajectories]

    # Identify non-outlier labels and sort them
    non_outlier_labels = sorted({label for label in cluster_labels if label != -1})
    
    # Map each non-outlier label to a sequential route number (starting at 0)
    label_to_route = {label: idx for idx, label in enumerate(non_outlier_labels, start=0)}
    
    # Save CSV file for each non-outlier cluster
    for label, route_num in label_to_route.items():
        # Filter flight IDs for trajectories with the current cluster label
        ids_in_cluster = [fid for fid, cl in zip(flight_ids, cluster_labels) if cl == label]
        filename = os.path.join(save_path, f"{combination}_R{route_num}.csv")
        pd.DataFrame({"flight_id": ids_in_cluster}).to_csv(filename, index=False)
        print(f"Saved {len(ids_in_cluster)} flight IDs for route {route_num} in file: {filename}")
    
    # Save CSV file for the excluded (outlier) flights (cluster label -1)
    excluded_ids = [fid for fid, cl in zip(flight_ids, cluster_labels) if cl == -1]
    filename = os.path.join(save_path, f"{combination}_excluded.csv")
    pd.DataFrame({"flight_id": excluded_ids}).to_csv(filename, index=False)
    print(f"Saved {len(excluded_ids)} excluded flight IDs in file: {filename}")

    # Create and save the representative path information for each non-outlier cluster
    rep_info = {}
    for label, rep_idx in representative_indices.items():
        if label == -1:
            continue
        route_num = label_to_route.get(label)
        rep_flight_id = trajectories[int(rep_idx)].flight_id
        rep_info[route_num] = rep_flight_id

    filename = os.path.join(save_path, f"{combination}_representative_paths.csv")
    pd.DataFrame(list(rep_info.items()), columns=["route_num", "representative_flight_id"]).to_csv(filename, index=False)
    print(f"Saved representative flight IDs for all routes in file: {filename}")

    return label_to_route, rep_info


def process_combination(combination, args):

    seed = 37
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load configuration
    config = load_config(args.config)

    save_path = os.path.join(args.save_path, combination)
    os.makedirs(save_path, exist_ok=True)

    # Load the dataset
    dataset_file = os.path.join(args.trajectories_dir, f"{combination}.pkl")
    dataset, trajectories = load_trajectory_data(dataset_file, config["data"])
    geo_extent = get_geographic_extent(trajectories)
    print(f"Loaded dataset from {dataset_file}")

    # if the length of the trajectory is greater than 1000, resample it to 1000 points
    n_samples = 500
    if len(trajectories[0]) > n_samples:
        print(f"Resampling trajectories to {n_samples} points")
        print('Dropping duplicates timestamps to aviod resampling issues')
        # trajectories = Traffic.from_flights([f.drop_duplicates(subset=["timestamp"], keep='first') for f in trajectories])
        cleaned_flights = (
            flight.drop_duplicates(subset=["timestamp"], keep="first")
            for flight in trajectories
        )
        trajectories = Traffic.from_flights(cleaned_flights)
        trajectories = (trajectories.resample(n_samples).unwrap().eval(max_workers=12, desc="resampling"))


    plot_trajectories(trajectories, geo_extent, save_path=os.path.join(save_path, "raw_trajectories.jpg"))
    print(f"Plotted raw trajectories to {save_path}/raw_trajectories.png")

    # Load the trained model.
    checkpoint_path = os.path.join(args.model_save_dir, f"{combination}.ckpt")
    model = load_trained_model(config["model"], dataset.parameters, checkpoint_path)
    print(f"Loaded model from {checkpoint_path}")

    # Extract latent representations.
    latent_vectors = extract_latent_representations(model, dataset.data)
    print(f"Extracted latent representations with shape: {latent_vectors.shape}")

    # Reduce the dimensionality of the latent vectors using PCA.
    latent_pca = reduce_dimensions(latent_vectors, n_components=2, random_state=seed)

    # Cluster the latent representations using Gaussian Mixture Model.
    cluster_labels_gmm = apply_gmm_clustering(latent_pca, n_components=6, random_state=seed)
    embedded_df_gmm = pd.DataFrame(latent_pca, columns=["X1", "X2"])
    embedded_df_gmm["label"] = cluster_labels_gmm

    plot_trajectory_and_embedding_clusters(
        traffic=trajectories,
        embedded_df=embedded_df_gmm,
        cluster_labels=cluster_labels_gmm,
        geo_extent=geo_extent,
        save_path=os.path.join(save_path, "gmm_clusters6.jpg"),
    )
    print(f"Plotted GMM clusters to {save_path}/gmm_clusters.png")

    # Cluster the latent representations using HDBSCAN.
    cluster_labels_hdbscan = apply_hdbscan_clustering(latent_pca, min_cluster_size=20)
    embedded_df_hdbscan = pd.DataFrame(latent_pca, columns=["X1", "X2"])
    embedded_df_hdbscan["label"] = cluster_labels_hdbscan
    plot_trajectory_and_embedding_clusters(
        traffic=trajectories,
        embedded_df=embedded_df_hdbscan,
        cluster_labels=cluster_labels_hdbscan,
        geo_extent=geo_extent,
        save_path=os.path.join(save_path, "hdbscan_clusters_with_outliers.jpg"),
        plot_outliers=True
    )
    print(f"Plotted HDBSCAN clusters to {save_path}/hdbscan_clusters_with_outliers.png")

    plot_trajectory_and_embedding_clusters(
        traffic=trajectories,
        embedded_df=embedded_df_hdbscan,
        cluster_labels=cluster_labels_hdbscan,
        geo_extent=geo_extent,
        save_path=os.path.join(save_path, "hdbscan_clusters_no_outliers.jpg"),
        plot_outliers=False
    )
    print(f"Plotted HDBSCAN clusters to {save_path}/hdbscan_clusters_no_outliers.png")

    # # Find representative paths
    # representative_indices = select_representative_paths(latent_vectors, cluster_labels_hdbscan)

    # # Plot representative paths
    # plot_trajectory_and_embedding_with_representative(
    #     traffic=trajectories,
    #     embedded_df=embedded_df_hdbscan,
    #     cluster_labels=cluster_labels_hdbscan,
    #     representative_indices=representative_indices,
    #     geo_extent=geo_extent,
    #     save_path=os.path.join(save_path, "hdbscan_clusters_with_reps.jpg"),
    #     combination=combination,
    #     plot_outliers=False,
    # )
    # print(f"Plotted HDBSCAN clusters with representative paths to {save_path}/hdbscan_clusters_with_reps.png")

    # # Save cluster lists and representative paths
    # label_to_route, rep_info = save_cluster_lists_and_representative_paths(
    #     trajectories, cluster_labels_hdbscan, representative_indices, save_path, combination
    # )


def main():
    parser = ArgumentParser(
        description="Cluster air traffic trajectories using the trained TCVAE models and visualize the clusters."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/tcvae_config.yaml",
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--trajectories_dir",
        type=str,
        default="data",
        help="Directory containing the trajectory pickle files",
    )
    parser.add_argument(
        "--model_save_dir",
        type=str,
        default="saved_models",
        help="Directory where the trained models are saved",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="results",
        help="Directory where the visualization figures will be saved",
    )
    args = parser.parse_args()


    combinations = find_matching_combinations(args.trajectories_dir, args.model_save_dir)


    for combination in combinations:
        print(f"Processing combination: {combination}")
        process_combination(combination, args)


if __name__ == "__main__":
    main()


