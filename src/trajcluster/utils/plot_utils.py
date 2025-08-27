# Functions for visualizing trajectories and clusters
from typing import List
from traffic.core import Traffic
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable
from cartopy.crs import EuroPP, PlateCarree
import matplotlib.cm as cm
from traffic.visualize.markers import rotate_marker, aircraft


def get_geographic_extent(traffic: Traffic, padding: float = 0.1) -> List[float]:
    """
    Compute the geographic extent (longitude and latitude bounds) of the trajectories,
    with optional padding added.
    
    Parameters:
        traffic (Traffic): Traffic object containing trajectory data.
        padding (float, optional): Extra padding to add to the bounds. Defaults to 0.1.
    
    Returns:
        List[float]: [lon_min, lon_max, lat_min, lat_max] with padding applied.
    """
    lon_min = traffic.data["longitude"].min()
    lon_max = traffic.data["longitude"].max()
    lat_min = traffic.data["latitude"].min()
    lat_max = traffic.data["latitude"].max()

    extent = [
        lon_min - padding,
        lon_max + padding,
        lat_min - padding,
        lat_max + padding,
    ]
    return extent



def plot_trajectories(
    trajectories,
    geographic_extent,
    save_path,
    altitude_column: str = "altitude",
    cmap_name: str = "viridis",
    alpha: float = 0.8,
    linewidth: float = 1.5,
    figsize: tuple = (16, 10)
) -> plt.Figure:
    """
    Creates a combined visualization with two subplots:
      1. A 2D map view of flight trajectories colored by altitude using a LineCollection.
      2. A 3D view of the same trajectories with altitude as the z-axis using a Line3DCollection.
    
    Parameters:
    -----------
    trajectories : Traffic
        The traffic data containing flight trajectories. Each flight is expected to have a `data`
        attribute with columns "longitude", "latitude", and the specified altitude_column.
    geographic_extent : List[float]
        The geographic extent for the 2D map [lon_min, lon_max, lat_min, lat_max]
    altitude_column : str, default="altitude"
        The column name for altitude data.
    cmap_name : str, default="viridis"
        The colormap name to use (e.g., viridis, plasma, jet).
    alpha : float, default=0.8
        The transparency of trajectory lines.
    linewidth : float, default=1.5
        The width of trajectory lines.
    figsize : tuple, default=(18, 9)
        Figure size (width, height) in inches.
    
    Returns:
    --------
    matplotlib.figure.Figure
        The figure object containing both plots.
    """

    # Create figure with two subplots
    fig = plt.figure(figsize=figsize)
    
    # Determine altitude range for consistent coloring
    # Assumes trajectories.data is a DataFrame-like object that can be concatenated
    altitudes = np.concatenate([flight.data[altitude_column].values for flight in trajectories])
    alt_min, alt_max = altitudes.min(), altitudes.max()
    norm = Normalize(vmin=alt_min, vmax=alt_max)
    cmap = plt.get_cmap(cmap_name)
    
    # ---------- 2D Map View (Left Subplot) ---------- #
    ax1 = fig.add_subplot(121, projection=EuroPP())


    # Prepare lists for segments and their colors
    segments_2d = []
    colors_2d = []
    
    for flight in trajectories:
        lons = flight.data["longitude"].values
        lats = flight.data["latitude"].values
        alts = flight.data[altitude_column].values
        
        # Create segments for consecutive points
        points = np.column_stack((lons, lats))
        segments = np.stack([points[:-1], points[1:]], axis=1)
        segments_2d.extend(segments)
        # Use the altitude at the beginning of each segment to determine its color
        colors_2d.extend([cmap(norm(alt)) for alt in alts[:-1]])
    
    # Create and add the LineCollection to the 2D axis
    lc2d = LineCollection(segments_2d, colors=colors_2d, linewidths=linewidth, alpha=alpha, transform=PlateCarree())
    ax1.add_collection(lc2d)
    
    # Add coastlines, borders, and gridlines
    ax1.coastlines()
    ax1.add_feature(cartopy.feature.BORDERS, linestyle=":", alpha=1.0)
    ax1.set_extent(geographic_extent, crs=PlateCarree())
    gridlines = ax1.gridlines(draw_labels=True, color="gray", alpha=0.5, linestyle="--")
    gridlines.top_labels = False
    gridlines.right_labels = False
    ax1.set_title("2D Map View", fontsize=14, pad=10)
    
    # Add a colorbar for altitude
    divider = make_axes_locatable(ax1)
    cax = divider.append_axes("right", size="2%", pad=0.1, axes_class=plt.Axes)
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=cax, orientation='vertical')
    cbar.set_label('Altitude (feet)', fontsize=12)
    
    # ---------- 3D Trajectory View (Right Subplot) ---------- #
    ax2 = fig.add_subplot(122, projection='3d')
    
    # Prepare lists for 3D segments and their colors
    segments_3d = []
    colors_3d = []
    
    for flight in trajectories:
        lons = flight.data["longitude"].values
        lats = flight.data["latitude"].values
        alts = flight.data[altitude_column].values
        
        # Create 3D segments as lists of coordinate triplets
        segs = [list(zip(lons[i:i+2], lats[i:i+2], alts[i:i+2])) for i in range(len(lons) - 1)]
        segments_3d.extend(segs)
        colors_3d.extend([cmap(norm(alt)) for alt in alts[:-1]])
    
    # Create and add the Line3DCollection to the 3D axis
    lc3d = Line3DCollection(segments_3d, colors=colors_3d, linewidths=linewidth, alpha=alpha)
    ax2.add_collection(lc3d)
    
    # Manually set axis limits for the 3D plot to ensure all data is visible
    all_lons = np.concatenate([flight.data["longitude"].values for flight in trajectories])
    all_lats = np.concatenate([flight.data["latitude"].values for flight in trajectories])
    all_alts = np.concatenate([flight.data[altitude_column].values for flight in trajectories])
    ax2.set_xlim(all_lons.min(), all_lons.max())
    ax2.set_ylim(all_lats.min(), all_lats.max())
    ax2.set_zlim(all_alts.min(), all_alts.max())
    
    # Set labels and title for 3D plot
    ax2.set_xlabel('Longitude', labelpad=10)
    ax2.set_ylabel('Latitude', labelpad=10)
    ax2.set_zlabel('Altitude (feet)', labelpad=5)
    ax2.set_title("3D Trajectory View", fontsize=14)
    
    # Enhance the 3D plot appearance
    ax2.xaxis.pane.fill = False
    ax2.yaxis.pane.fill = False
    ax2.zaxis.pane.fill = False
    ax2.xaxis.pane.set_edgecolor('gray')
    ax2.yaxis.pane.set_edgecolor('gray')
    ax2.zaxis.pane.set_edgecolor('gray')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.view_init(elev=30, azim=-60)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return fig


def plot_trajectory_and_embedding_clusters(
    traffic: Traffic,
    embedded_df: pd.DataFrame,
    cluster_labels: List[int],
    geo_extent: List[float],
    save_path: str,
    plot_outliers: bool = True,  # Whether to plot outlier trajectories
) -> None:
    # If not plotting outliers, filter them out
    if not plot_outliers:
        filtered = [(traj, label) for traj, label in zip(traffic, cluster_labels) if label != -1]
        if filtered:
            traffic, cluster_labels = zip(*filtered)
            traffic = list(traffic)
            cluster_labels = list(cluster_labels)
        else:
            traffic, cluster_labels = [], []
        embedded_df = embedded_df[embedded_df["label"] != -1]
    
    # For non-outlier clusters, assign colors from your palette.
    non_outlier_labels = sorted([label for label in embedded_df["label"].unique() if label != -1])
    
    # When plotting outliers, assign them a default color (e.g., light gray)
    default_outlier_color = "#d3d3d3"  # light gray

    colors = ['#4363d8',  # bold blue
              '#e6194B',  # bright red
              '#3cb44b',  # bright green
              '#f58231',  # orange
              '#854d0e',  # brown
              '#0891b2',  # deep cyan
              '#2f4858',  # dark blue-grey
              '#292524',  # dark grey
              '#7c2d12']  # dark red-brown
    
    num_labels = len(non_outlier_labels)
    if num_labels > len(colors):
        cmap = plt.get_cmap("tab20")
        colors = [cmap(i) for i in range(num_labels)]
    
    # Build mapping only for non-outlier clusters (for the legend)
    label_to_color = {label: colors[i] for i, label in enumerate(non_outlier_labels)}
    
    # For plotting, assign:
    # - non-outlier points: use label_to_color,
    # - outlier points (label -1): use default_outlier_color.
    def get_color(label):
        return default_outlier_color if label == -1 else label_to_color[label]
    
    point_colors = [get_color(label) for label in embedded_df["label"]]
    
    # Create the figure and subplots
    fig = plt.figure(figsize=(22, 10), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 1.5])
    
    # Plot trajectories on a geographic map (left subplot)
    ax_map = fig.add_subplot(gs[0, 0], projection=ccrs.EuroPP())
    ax_map.coastlines()
    ax_map.add_feature(cartopy.feature.BORDERS, linestyle=":", alpha=1.0)
    ax_map.set_extent(geo_extent)
    
    for traj, label in zip(traffic, cluster_labels):
        traj.plot(ax=ax_map, alpha=0.2, color=get_color(label))
    
    gridlines = ax_map.gridlines(draw_labels=True, color="gray", alpha=0.5, linestyle="--")
    gridlines.top_labels = False
    gridlines.right_labels = False
    ax_map.set_title("Flight Trajectories by Cluster", fontsize=16)
    ax_map.set_xlabel("Longitude", fontsize=14)
    ax_map.set_ylabel("Latitude", fontsize=14)
    
    # Plot the PCA 2D latent space (middle subplot)
    ax_scatter = fig.add_subplot(gs[0, 1])
    ax_scatter.scatter(
        embedded_df["X1"],
        embedded_df["X2"],
        s=30,
        c=point_colors,
        alpha=0.7,
        edgecolors="k",
        linewidth=0.5,
    )
    ax_scatter.set_xlabel("Principal Component 1", fontsize=14)
    ax_scatter.set_ylabel("Principal Component 2", fontsize=14)
    ax_scatter.set_title("PCA Embedding Clusters", fontsize=16)
    
    # Build the legend:
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=label_to_color[label],
                   markersize=10, label=f'Cluster {label}')
        for label in non_outlier_labels
    ]
    # If outliers are plotted and exist, add an extra legend entry
    if plot_outliers and (-1 in embedded_df["label"].unique()):
        legend_elements.append(
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=default_outlier_color,
                       markersize=10, label='Outlier')
        )
    ax_scatter.legend(handles=legend_elements, loc='best')
    
    # Plot 3D trajectories (right subplot)
    ax_3d = fig.add_subplot(gs[0, 2], projection='3d')
    # max_trajectories = min(1000, len(traffic))
    for traj, label in zip(traffic, cluster_labels):
        lons = traj.data["longitude"].values
        lats = traj.data["latitude"].values
        alts = traj.data["altitude"].values
        ax_3d.plot(lons, lats, alts, color=get_color(label), linewidth=1, alpha=0.4)

    # Manually set axis limits for the 3D plot to ensure all data is visible
    all_lons = np.concatenate([flight.data["longitude"].values for flight in traffic])
    all_lats = np.concatenate([flight.data["latitude"].values for flight in traffic])
    all_alts = np.concatenate([flight.data["altitude"].values for flight in traffic])
    ax_3d.set_xlim(all_lons.min(), all_lons.max())
    ax_3d.set_ylim(all_lats.min(), all_lats.max())
    ax_3d.set_zlim(all_alts.min(), all_alts.max())



    # Set labels and title for 3D plot
    ax_3d.set_xlabel('Longitude', labelpad=10)
    ax_3d.set_ylabel('Latitude', labelpad=10)
    ax_3d.set_zlabel('Altitude (feet)', labelpad=5)
    ax_3d.set_title("3D Flight Trajectory by cluster ", fontsize=14)
    

    # Improve 3D plot appearance
    ax_3d.xaxis.pane.fill = False
    ax_3d.yaxis.pane.fill = False
    ax_3d.zaxis.pane.fill = False
    ax_3d.xaxis.pane.set_edgecolor('gray')
    ax_3d.yaxis.pane.set_edgecolor('gray')
    ax_3d.zaxis.pane.set_edgecolor('gray')
    ax_3d.grid(True, linestyle='--', alpha=0.6)
    
    # Customizable 3D view angle parameters (modified for better viewing angle)
    elev = 35  # Elevation angle (up/down viewing angle)
    azim = -45  # Azimuth angle (rotation around z-axis)
    ax_3d.view_init(elev=elev, azim=azim)
    
    plt.tight_layout()
    

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    # close the figure
    plt.close(fig)


def plot_trajectory_and_embedding_with_representative(
    traffic,
    embedded_df: pd.DataFrame,
    cluster_labels: List[int],
    representative_indices: dict,
    geo_extent: List[float],
    save_path: str,
    combination: str,
    plot_outliers: bool = True,
) -> None:
    """
    Plot trajectories and their 2D embedding clusters with representative paths overlaid.
    All trajectories are shown with reduced alpha, and for each cluster the representative 
    trajectory (given by representative_indices) is highlighted with thicker and more prominent style.
    
    Parameters:
        traffic: Traffic object (list-like of trajectories).
        embedded_df (pd.DataFrame): DataFrame with PCA embedding (columns "X1" and "X2") and cluster "label".
        cluster_labels (List[int]): List of cluster labels for each trajectory.
        geo_extent (List[float]): Geographic extent [lon_min, lon_max, lat_min, lat_max].
        representative_indices (dict): Dictionary mapping cluster label to the representative trajectory index.
        save_path (str): File path to save the figure.
        plot_outliers (bool, optional): Whether to plot outlier trajectories (e.g. label == -1). Defaults to True.
    """
    # Optionally filter out outliers
    if not plot_outliers:
        filtered = [(traj, label) for traj, label in zip(traffic, cluster_labels) if label != -1]
        if filtered:
            filtered_traffic, filtered_cluster_labels = zip(*filtered)
            filtered_traffic = list(filtered_traffic)
            filtered_cluster_labels = list(filtered_cluster_labels)
        else:
            traffic, cluster_labels = [], []
        embedded_df = embedded_df[embedded_df["label"] != -1]
        #  Do not reset index if you want to map back to the original DataFrame index
        # embedded_df.reset_index(drop=True, inplace=True)

        # remove outliers from representative_indices
        representative_indices = {label: idx for label, idx in representative_indices.items() if label != -1}


    # Determine colors for clusters
    non_outlier_labels = sorted([label for label in np.unique(embedded_df["label"]) if label != -1])
    default_outlier_color = "#d3d3d3"  # light gray for outliers

    colors = [
        "#4363d8",  # bold blue
        "#e6194B",  # bright red
        "#3cb44b",  # bright green
        "#f58231",  # orange
        "#854d0e",  # brown
        "#0891b2",  # deep cyan
        "#2f4858",  # dark blue-grey
        "#292524",  # dark grey
        "#7c2d12",  # dark red-brown
    ]
    num_labels = len(non_outlier_labels)
    if num_labels > len(colors):
        cmap = plt.get_cmap("tab20")
        colors = [cmap(i) for i in range(num_labels)]

    label_to_color = {label: colors[i] for i, label in enumerate(non_outlier_labels)}

    def get_color(label):
        return default_outlier_color if label == -1 else label_to_color[label]

    # Colors for scatter plot (one per point)
    point_colors = [get_color(label) for label in embedded_df["label"]]

    # Create figure with three subplots: map, PCA scatter, and 3D trajectories.
    fig = plt.figure(figsize=(22, 10), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 1.5])

    # 1. Plot trajectories on geographic map (left subplot)
    ax_map = fig.add_subplot(gs[0, 0], projection=ccrs.EuroPP())
    ax_map.coastlines()
    ax_map.add_feature(cartopy.feature.BORDERS, linestyle=":", alpha=1.0)
    ax_map.set_extent(geo_extent)

    # for traj, label in zip(filtered_traffic, filtered_cluster_labels):
    #     traj.plot(ax=ax_map, alpha=0.1, color=get_color(label))

    # Overlay the representative trajectory for each cluster with higher alpha and thicker linewidth
    # is_departure = combination.split('_')[1] == 'D'
    is_departure = False
    for label, rep_idx in representative_indices.items():
        rep_traj = traffic[int(rep_idx)]
        rep_traj.plot(ax=ax_map, alpha=1.0, color=get_color(label), linewidth=3.0)
        if is_departure:
            rep_mark = rep_traj.at_ratio(0.9)
            rep_mark.plot(
                ax=ax_map,
                color=get_color(label),
                marker=rotate_marker(aircraft, rep_mark.track+180),
                edgecolor="black",
                s=1000,
                text_kw=dict(s=""),  # no text associated
                zorder=10  # Ensure the marker is on top
            )
        else:
            rep_mark = rep_traj.at_ratio(0.1)
            rep_mark.plot(
                ax=ax_map,
                color=get_color(label),
                marker=rotate_marker(aircraft, rep_mark.track),
                edgecolor="black",
                s=1000,
                text_kw=dict(s=""),  # no text associated
                zorder=10  # Ensure the marker is on top
            )

    gridlines = ax_map.gridlines(draw_labels=True, color="gray", alpha=0.5, linestyle="--")
    gridlines.top_labels = False
    gridlines.right_labels = False
    ax_map.set_title("Representative Paths of each Cluster", fontsize=16)
    ax_map.set_xlabel("Longitude", fontsize=14)
    ax_map.set_ylabel("Latitude", fontsize=14)

    # 2. Plot the PCA 2D latent space (middle subplot)
    ax_scatter = fig.add_subplot(gs[0, 1])
    # Plot all points (faded)

    ax_scatter.scatter(
        embedded_df["X1"],
        embedded_df["X2"],
        s=30,
        c=point_colors,
        alpha=0.1,
        edgecolors="k",
        linewidth=0.5,
    )
    # Overlay representative points
    for label, rep_idx in representative_indices.items():
        rep_point = embedded_df.loc[int(rep_idx)]
        ax_scatter.scatter(
            rep_point["X1"],
            rep_point["X2"],
            s=300,
            c=[get_color(label)],
            alpha=1.0,
            edgecolors="black",
            linewidth=1.5,
            marker="*",
            label=f"Rep. Cluster {label}",
        )
    ax_scatter.set_xlabel("Principal Component 1", fontsize=14)
    ax_scatter.set_ylabel("Principal Component 2", fontsize=14)
    ax_scatter.set_title("PCA Embedding Clusters with Reps", fontsize=16)
    # Build legend only for representative points
    ax_scatter.legend(loc='best')

    # 3. Plot 3D trajectories (right subplot)
    ax_3d = fig.add_subplot(gs[0, 2], projection='3d')

    # for traj, label in zip(filtered_traffic, filtered_cluster_labels):
    #     lons = traj.data["longitude"].values
    #     lats = traj.data["latitude"].values
    #     alts = traj.data["altitude"].values
    #     ax_3d.plot(lons, lats, alts, color=get_color(label), linewidth=1, alpha=0.4)

    # Overlay representative trajectories with thicker lines
    for label, rep_idx in representative_indices.items():
        rep_traj = traffic[int(rep_idx)]
        lons = rep_traj.data["longitude"].values
        lats = rep_traj.data["latitude"].values
        alts = rep_traj.data["altitude"].values
        ax_3d.plot(lons, lats, alts, color=get_color(label), linewidth=2.5, alpha=1.0)


    # Manually set axis limits for the 3D plot to ensure all data is visible
    all_lons = np.concatenate([flight.data["longitude"].values for flight in traffic])
    all_lats = np.concatenate([flight.data["latitude"].values for flight in traffic])
    all_alts = np.concatenate([flight.data["altitude"].values for flight in traffic])
    ax_3d.set_xlim(all_lons.min(), all_lons.max())
    ax_3d.set_ylim(all_lats.min(), all_lats.max())
    ax_3d.set_zlim(all_alts.min(), all_alts.max())
    
    ax_3d.set_xlabel('Longitude', labelpad=10)
    ax_3d.set_ylabel('Latitude', labelpad=10)
    ax_3d.set_zlabel('Altitude (feet)', labelpad=5)
    ax_3d.set_title("3D Trajectory of Representative Paths", fontsize=14)
    
    # Improve 3D plot appearance
    ax_3d.xaxis.pane.fill = False
    ax_3d.yaxis.pane.fill = False
    ax_3d.zaxis.pane.fill = False
    ax_3d.xaxis.pane.set_edgecolor('gray')
    ax_3d.yaxis.pane.set_edgecolor('gray')
    ax_3d.zaxis.pane.set_edgecolor('gray')
    ax_3d.grid(True, linestyle='--', alpha=0.6)
    
    # Customizable 3D view angle parameters (modified for better viewing angle)
    elev = 35  # Elevation angle (up/down viewing angle)
    azim = -45  # Azimuth angle (rotation around z-axis)
    ax_3d.view_init(elev=elev, azim=azim)
    
    plt.tight_layout()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

