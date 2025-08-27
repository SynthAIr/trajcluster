import mlflow
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.ticker import FuncFormatter
from collections import defaultdict
from pathlib import Path


def fetch_runs(experiment_id: str) -> pd.DataFrame:
    """
    Fetch runs for the specified MLflow experiment.

    Args:
        experiment_id: The MLflow experiment ID.

    Returns:
        A DataFrame with run_id, kl_loss, recon_loss, and train_loss.
    """
    runs = mlflow.search_runs(experiment_ids=[experiment_id])
    return runs[['run_id', 'metrics.kl_loss', 'metrics.recon_loss', 'metrics.train_loss']]


def fetch_metrics(run_id: str, selected_metrics: list) -> pd.DataFrame:
    """
    Retrieve the metric history for a given run ID and selected metrics.

    Args:
        run_id: The run identifier.
        selected_metrics: List of metric names to fetch.

    Returns:
        A DataFrame with metric values indexed by training step.
    """
    client = mlflow.tracking.MlflowClient()
    metrics_data = defaultdict(lambda: {"step": None})

    # Loop through each metric and record values by step.
    for metric in selected_metrics:
        history = client.get_metric_history(run_id, metric)
        for entry in history:
            step = entry.step
            if metrics_data[step]["step"] is None:
                metrics_data[step]["step"] = step
            metrics_data[step][metric] = entry.value

    df = pd.DataFrame(list(metrics_data.values()))
    return df.sort_values(by="step").reset_index(drop=True)


def thousands_formatter(x, pos):
    """
    Format x-axis ticks to use 'k' notation for values >= 1000.
    """
    if x >= 1000:
        return f'{x/1000:.1f}k'
    return str(int(x))


# def plot_metrics(df: pd.DataFrame, figure_save_path: str) -> None:
#     """
#     Plot training metrics from the DataFrame.

#     This function creates two plots: one for the overall training metrics and one zooming
#     into the last 500 steps. It also annotates a transition point where the reconstruction loss becomes negative.

#     Args:
#         df: DataFrame containing at least 'step', 'kl_loss', 'recon_loss', and 'train_loss'.
#         figure_save_path: File path to save the plot.
#     """
#     # Rename columns for a clearer plot legend.
#     df = df.rename(
#         columns={
#             'kl_loss': 'KL Loss',
#             'recon_loss': 'Reconstruction Loss',
#             'train_loss': 'Train Loss'
#         }
#     )

#     # Set style and context for the plots.
#     plt.style.use('seaborn-v0_8-whitegrid')
#     sns.set_context("paper", font_scale=1.2)

#     # Create figure and two subplots.
#     fig, axes = plt.subplots(2, 1, figsize=(10, 12), gridspec_kw={'height_ratios': [2, 1]})
#     colors = {'KL Loss': '#8884d8', 'Reconstruction Loss': '#82ca9d', 'Train Loss': '#ff7300'}

#     # Plot overall training metrics.
#     for metric, color in colors.items():
#         axes[0].plot(df['step'], df[metric], label=metric, color=color, linewidth=2, alpha=0.9)
#     axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.7)
#     axes[0].set_title('TCVAE Training Metrics (B738_A_17)', fontsize=16, fontweight='bold')
#     axes[0].set_xlabel('Training Step', fontsize=12)
#     axes[0].set_ylabel('Loss Value', fontsize=12)
#     axes[0].legend(frameon=True, loc='best')
#     axes[0].ticklabel_format(style='sci', axis='x', scilimits=(0, 0))

#     # Plot detailed view for the last 500 steps.
#     last_n_steps = 500
#     last_steps_df = df.iloc[-last_n_steps:]
#     for metric, color in colors.items():
#         axes[1].plot(last_steps_df['step'], last_steps_df[metric], label=metric, color=color, linewidth=2, alpha=0.9)
#     axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.7)
#     axes[1].set_title(f'Detailed View (Last {last_n_steps} Steps)', fontsize=14)
#     axes[1].set_xlabel('Training Step', fontsize=12)
#     axes[1].set_ylabel('Loss Value', fontsize=12)
#     axes[1].ticklabel_format(style='sci', axis='x', scilimits=(0, 0))

#     # Add grid and apply x-axis formatter.
#     for ax in axes:
#         ax.grid(True, alpha=0.3)
#         ax.xaxis.set_major_formatter(FuncFormatter(thousands_formatter))

#     plt.tight_layout()
#     fig.subplots_adjust(hspace=0.3)

#     # Annotate transition where reconstruction loss first becomes negative.
#     try:
#         transition_idx = df[df['Reconstruction Loss'] < 0].first_valid_index()
#         transition_step = df.loc[transition_idx, 'step']
#         transition_val = df.loc[transition_idx, 'Reconstruction Loss']
#         axes[0].annotate(
#             'Transition to negative\nreconstruction loss',
#             xy=(transition_step, transition_val),
#             xytext=(transition_step + 200, transition_val + 200),
#             arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
#             fontsize=10
#         )
#     except Exception:
#         # In case no negative reconstruction loss is found.
#         pass

#     # Add summary statistics text box.
#     summary_text = '\n'.join((
#         'Summary Statistics:',
#         f'Final KL Loss: {df["KL Loss"].iloc[-1]:.2f}',
#         f'Final Reconstruction Loss: {df["Reconstruction Loss"].iloc[-1]:.2f}',
#         f'Final Train Loss: {df["Train Loss"].iloc[-1]:.2f}',
#         f'Min Train Loss: {df["Train Loss"].min():.2f} (step {df["step"].iloc[df["Train Loss"].idxmin()]})'
#     ))
#     props = dict(boxstyle='round', facecolor='white', alpha=0.7)
#     axes[0].text(0.02, 0.02, summary_text, transform=axes[0].transAxes, fontsize=10,
#                  verticalalignment='bottom', bbox=props)

#     # Save and close the plot.
#     plt.savefig(figure_save_path, dpi=300, bbox_inches='tight')
#     print(f"Training metrics plot saved to {figure_save_path}.")
#     plt.close()

def plot_metrics(df: pd.DataFrame, figure_save_path: str) -> None:
    """
    Plot training metrics from the DataFrame.
    This function creates a single plot for the overall training metrics and
    annotates a transition point where the reconstruction loss becomes negative.
    
    Args:
        df: DataFrame containing at least 'step', 'kl_loss', 'recon_loss', and 'train_loss'.
        figure_save_path: File path to save the plot.
    """
    # Rename columns for a clearer plot legend.
    df = df.rename(
        columns={
            'kl_loss': 'KL Loss',
            'recon_loss': 'Reconstruction Loss',
            'train_loss': 'Train Loss'
        }
    )
    
    # Set style and context for the plots.
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_context("paper", font_scale=1.2)
    
    # Create figure with single plot
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {'KL Loss': '#8884d8', 'Reconstruction Loss': '#82ca9d', 'Train Loss': '#ff7300'}
    
    # Plot overall training metrics.
    for metric, color in colors.items():
        ax.plot(df['step'], df[metric], label=metric, color=color, linewidth=2, alpha=0.9)
    
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.7)
    ax.set_title('TCVAE Training Metrics (B738_A_17)', fontsize=16, fontweight='bold')
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Loss Value', fontsize=12)
    ax.legend(frameon=True, loc='best')
    ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    
    # Add grid and apply x-axis formatter.
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(FuncFormatter(thousands_formatter))
    
    # Annotate transition where reconstruction loss first becomes negative.
    try:
        transition_idx = df[df['Reconstruction Loss'] < 0].first_valid_index()
        transition_step = df.loc[transition_idx, 'step']
        transition_val = df.loc[transition_idx, 'Reconstruction Loss']
        ax.annotate(
            'Transition to negative\nreconstruction loss',
            xy=(transition_step, transition_val),
            xytext=(transition_step + 200, transition_val + 200),
            arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
            fontsize=10
        )
    except Exception:
        # In case no negative reconstruction loss is found.
        pass
    
    # Add summary statistics text box.
    summary_text = '\n'.join((
        'Summary Statistics:',
        f'Final KL Loss: {df["KL Loss"].iloc[-1]:.2f}',
        f'Final Reconstruction Loss: {df["Reconstruction Loss"].iloc[-1]:.2f}',
        f'Final Train Loss: {df["Train Loss"].iloc[-1]:.2f}',
        f'Min Train Loss: {df["Train Loss"].min():.2f} (step {df["step"].iloc[df["Train Loss"].idxmin()]})'
    ))
    
    props = dict(boxstyle='round', facecolor='white', alpha=0.7)
    ax.text(0.02, 0.02, summary_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='bottom', bbox=props)
    
    plt.tight_layout()
    
    # Save and close the plot.
    plt.savefig(figure_save_path, dpi=300, bbox_inches='tight')
    print(f"Training metrics plot saved to {figure_save_path}.")
    plt.close()


def main():
    """
    Main function to fetch MLflow runs, retrieve metric history, and plot training metrics.
    """
    experiment_id = "571906271075211367"
    run_id = "705bf90877f6416b959fd42f25d3e9b1"
    selected_metrics = ["kl_loss", "recon_loss", "train_loss"]


    mlruns_path = Path(__file__).parent.parent / "mlruns"
    mlflow.set_tracking_uri(f"file://{mlruns_path}")
    print(f"MLflow tracking URI set to {mlflow.get_tracking_uri()}.")


    # figure_save_path = ".figures/tcvae_training_metrics.png"
    figure_save_path = Path(__file__).parent.parent / "results" / "tcvae_training_metrics.png"

    # Fetch run details and metrics.
    runs_df = fetch_runs(experiment_id)
    print(f"Found {len(runs_df)} runs.")
    print(runs_df)

    metrics_df = fetch_metrics(run_id, selected_metrics)

    plot_metrics(metrics_df, figure_save_path)



if __name__ == "__main__":
    main()
