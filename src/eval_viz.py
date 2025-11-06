"""
Evaluation metrics, visualization functions, clustering evaluation, and dimensionality reduction.
Provides comprehensive analysis and plotting capabilities for MNIST models.
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report, roc_curve, auc, roc_auc_score, log_loss,
    calibration_curve, brier_score_loss
)
from sklearn.preprocessing import label_binarize
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE, Isomap
import warnings
import logging

# Suppress matplotlib warnings
warnings.filterwarnings('ignore', category=UserWarning)
plt.style.use('default')  # Use default style for better compatibility

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate(y_true: np.ndarray, 
             y_pred: np.ndarray, 
             y_proba: Optional[np.ndarray] = None,
             class_names: Optional[List[str]] = None) -> Dict[str, float]:
    """
    Comprehensive evaluation of classification results.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities (optional)
        class_names: Names of classes (optional)
        
    Returns:
        Dictionary of evaluation metrics
    """
    metrics = {}
    
    # Basic accuracy
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    
    # Per-class and macro/weighted metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    # Store per-class metrics
    n_classes = len(np.unique(y_true))
    for i in range(n_classes):
        class_name = class_names[i] if class_names else f"class_{i}"
        metrics[f'precision_{class_name}'] = precision[i]
        metrics[f'recall_{class_name}'] = recall[i]
        metrics[f'f1_{class_name}'] = f1[i]
        metrics[f'support_{class_name}'] = support[i]
    
    # Macro and weighted averages
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    metrics.update({
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted
    })
    
    # Top-k accuracy
    if y_proba is not None:
        for k in [2, 3, 5]:
            if k <= y_proba.shape[1]:
                top_k_pred = np.argsort(y_proba, axis=1)[:, -k:]
                top_k_acc = np.mean([y_true[i] in top_k_pred[i] for i in range(len(y_true))])
                metrics[f'top_{k}_accuracy'] = top_k_acc
        
        # Log loss
        try:
            metrics['log_loss'] = log_loss(y_true, y_proba)
        except ValueError:
            pass
        
        # ROC AUC (one-vs-rest for multiclass)
        try:
            if len(np.unique(y_true)) > 2:
                metrics['roc_auc_ovr'] = roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro')
            else:
                metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
        except ValueError:
            pass
        
        # Calibration metrics
        try:
            calibration_metrics = evaluate_calibration(y_true, y_proba)
            metrics.update(calibration_metrics)
        except Exception as e:
            logger.warning(f"Could not compute calibration metrics: {e}")
    
    logger.info(f"Evaluation completed. Accuracy: {metrics['accuracy']:.4f}, F1-macro: {metrics['f1_macro']:.4f}")
    return metrics


def evaluate_calibration(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    """
    Evaluate model calibration using reliability diagrams and ECE.
    
    Args:
        y_true: True labels
        y_proba: Prediction probabilities
        n_bins: Number of bins for calibration curve
        
    Returns:
        Dictionary of calibration metrics
    """
    # For multiclass, use the predicted class probabilities
    y_pred = np.argmax(y_proba, axis=1)
    max_proba = np.max(y_proba, axis=1)
    correct = (y_pred == y_true).astype(int)
    
    # Compute ECE (Expected Calibration Error)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (max_proba > bin_lower) & (max_proba <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = correct[in_bin].mean()
            avg_confidence_in_bin = max_proba[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    # Brier score (for binary problems, adapt for multiclass)
    try:
        brier = brier_score_loss(y_true, max_proba, pos_label=1)  # Simplified
    except:
        brier = np.nan
    
    return {
        'expected_calibration_error': ece,
        'brier_score': brier,
        'max_confidence_mean': max_proba.mean(),
        'max_confidence_std': max_proba.std()
    }


def plot_confusion_matrix(y_true: np.ndarray, 
                         y_pred: np.ndarray,
                         class_names: Optional[List[str]] = None,
                         save_path: Optional[str] = None,
                         figsize: Tuple[int, int] = (8, 6)) -> plt.Figure:
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names of classes
        save_path: Path to save plot
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot with seaborn for better aesthetics
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=class_names or range(cm.shape[1]),
                yticklabels=class_names or range(cm.shape[0]))
    
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to {save_path}")
    
    return fig


def plot_roc_per_class(y_true: np.ndarray, 
                      y_proba: np.ndarray,
                      class_names: Optional[List[str]] = None,
                      save_path: Optional[str] = None,
                      figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
    """
    Plot ROC curves for each class (one-vs-rest).
    
    Args:
        y_true: True labels
        y_proba: Prediction probabilities
        class_names: Names of classes
        save_path: Path to save plot
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    n_classes = y_proba.shape[1]
    
    # Binarize the output
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.Set1(np.linspace(0, 1, n_classes))
    
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        
        class_name = class_names[i] if class_names else f'Class {i}'
        ax.plot(fpr, tpr, color=colors[i], lw=2,
                label=f'{class_name} (AUC = {roc_auc:.3f})')
    
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves (One-vs-Rest)')
    ax.legend(loc="lower right", fontsize='small')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved ROC curves to {save_path}")
    
    return fig


def plot_calibration_curve(y_true: np.ndarray,
                          y_proba: np.ndarray,
                          n_bins: int = 10,
                          save_path: Optional[str] = None,
                          figsize: Tuple[int, int] = (8, 6)) -> plt.Figure:
    """
    Plot calibration curve (reliability diagram).
    
    Args:
        y_true: True labels
        y_proba: Prediction probabilities
        n_bins: Number of bins
        save_path: Path to save plot
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    # Use max probability and whether prediction was correct
    y_pred = np.argmax(y_proba, axis=1)
    max_proba = np.max(y_proba, axis=1)
    correct = (y_pred == y_true).astype(int)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Calibration curve
    fraction_of_positives, mean_predicted_value = calibration_curve(
        correct, max_proba, n_bins=n_bins
    )
    
    ax1.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
    ax1.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    ax1.set_xlabel('Mean Predicted Probability')
    ax1.set_ylabel('Fraction of Positives')
    ax1.set_title('Calibration Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Histogram of probabilities
    ax2.hist(max_proba, bins=n_bins, alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Mean Predicted Probability')
    ax2.set_ylabel('Count')
    ax2.set_title('Distribution of Predictions')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved calibration curve to {save_path}")
    
    return fig


def plot_tsne(X: np.ndarray, 
              y: np.ndarray,
              perplexity: int = 30,
              n_iter: int = 1000,
              class_names: Optional[List[str]] = None,
              save_path: Optional[str] = None,
              figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
    """
    Plot t-SNE visualization.
    
    Args:
        X: Feature matrix
        y: Labels
        perplexity: t-SNE perplexity parameter
        n_iter: Number of iterations
        class_names: Names of classes
        save_path: Path to save plot
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    logger.info(f"Computing t-SNE with perplexity={perplexity}, n_iter={n_iter}")
    
    # Subsample if too large
    if len(X) > 5000:
        idx = np.random.choice(len(X), 5000, replace=False)
        X_sample = X[idx]
        y_sample = y[idx]
        logger.info("Subsampled 5000 points for t-SNE")
    else:
        X_sample = X
        y_sample = y
    
    # Compute t-SNE
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter, 
                random_state=42, init='pca', learning_rate='auto')
    X_tsne = tsne.fit_transform(X_sample)
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    unique_labels = np.unique(y_sample)
    colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = y_sample == label
        class_name = class_names[label] if class_names else f'Class {label}'
        ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                  c=[colors[i]], label=class_name, alpha=0.6, s=20)
    
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_title(f't-SNE Visualization (perplexity={perplexity})')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved t-SNE plot to {save_path}")
    
    return fig


def plot_pca_explained_variance(X: np.ndarray,
                               n_components: int = 50,
                               save_path: Optional[str] = None,
                               figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
    """
    Plot PCA explained variance.
    
    Args:
        X: Feature matrix
        n_components: Number of components to analyze
        save_path: Path to save plot
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    logger.info(f"Computing PCA explained variance for {n_components} components")
    
    pca = PCA(n_components=n_components)
    pca.fit(X)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Individual explained variance
    ax1.bar(range(1, len(pca.explained_variance_ratio_) + 1), 
            pca.explained_variance_ratio_)
    ax1.set_xlabel('Principal Component')
    ax1.set_ylabel('Explained Variance Ratio')
    ax1.set_title('Individual Explained Variance')
    ax1.grid(True, alpha=0.3)
    
    # Cumulative explained variance
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    ax2.plot(range(1, len(cumsum) + 1), cumsum, 'bo-')
    ax2.axhline(y=0.95, color='r', linestyle='--', label='95% variance')
    ax2.axhline(y=0.99, color='g', linestyle='--', label='99% variance')
    ax2.set_xlabel('Number of Components')
    ax2.set_ylabel('Cumulative Explained Variance')
    ax2.set_title('Cumulative Explained Variance')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved PCA variance plot to {save_path}")
    
    return fig


def plot_misclassified_examples(X: np.ndarray,
                               y_true: np.ndarray,
                               y_pred: np.ndarray,
                               y_proba: Optional[np.ndarray] = None,
                               n_examples: int = 20,
                               image_shape: Tuple[int, int] = (28, 28),
                               save_path: Optional[str] = None,
                               figsize: Tuple[int, int] = (15, 8)) -> plt.Figure:
    """
    Plot misclassified examples.
    
    Args:
        X: Feature matrix (flattened images)
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities
        n_examples: Number of examples to show
        image_shape: Shape to reshape images to
        save_path: Path to save plot
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    # Find misclassified examples
    misclassified = np.where(y_true != y_pred)[0]
    
    if len(misclassified) == 0:
        logger.warning("No misclassified examples found!")
        return None
    
    # Sort by confidence (if available) - show most confident wrong predictions
    if y_proba is not None:
        max_proba = np.max(y_proba[misclassified], axis=1)
        sorted_idx = np.argsort(max_proba)[::-1]  # Descending order
        misclassified = misclassified[sorted_idx]
    
    # Limit to requested number
    misclassified = misclassified[:n_examples]
    
    # Create subplots
    n_cols = min(10, len(misclassified))
    n_rows = (len(misclassified) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, idx in enumerate(misclassified):
        row = i // n_cols
        col = i % n_cols
        
        # Reshape and plot image
        img = X[idx].reshape(image_shape)
        axes[row, col].imshow(img, cmap='gray')
        
        # Title with true vs predicted
        title = f'T:{y_true[idx]} P:{y_pred[idx]}'
        if y_proba is not None:
            conf = np.max(y_proba[idx])
            title += f'\nConf:{conf:.2f}'
        
        axes[row, col].set_title(title, fontsize=8)
        axes[row, col].axis('off')
    
    # Hide empty subplots
    for i in range(len(misclassified), n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].axis('off')
    
    plt.suptitle('Misclassified Examples (T=True, P=Predicted)', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved misclassified examples to {save_path}")
    
    return fig


def create_model_comparison_table(results: List[Dict[str, Any]], 
                                 save_path: Optional[str] = None) -> pd.DataFrame:
    """
    Create comparison table of model results.
    
    Args:
        results: List of result dictionaries
        save_path: Path to save CSV
        
    Returns:
        Comparison DataFrame
    """
    comparison_data = []
    
    for result in results:
        row = {
            'model_name': result.get('model_name', 'Unknown'),
            'feature_mode': result.get('feature_mode', 'Unknown'),
            'search_type': result.get('search_type', 'Unknown'),
            'accuracy': result.get('metrics', {}).get('accuracy', np.nan),
            'f1_macro': result.get('metrics', {}).get('f1_macro', np.nan),
            'f1_weighted': result.get('metrics', {}).get('f1_weighted', np.nan),
            'training_time': result.get('training_time', np.nan),
            'best_params': str(result.get('best_params', {}))
        }
        comparison_data.append(row)
    
    df = pd.DataFrame(comparison_data)
    
    # Sort by accuracy descending
    df = df.sort_values('accuracy', ascending=False)
    
    if save_path:
        df.to_csv(save_path, index=False)
        logger.info(f"Saved model comparison table to {save_path}")
    
    return df


def save_plots_summary(plots_dir: str, 
                      model_name: str,
                      y_true: np.ndarray,
                      y_pred: np.ndarray,
                      y_proba: Optional[np.ndarray] = None,
                      X: Optional[np.ndarray] = None) -> List[str]:
    """
    Generate and save all evaluation plots.
    
    Args:
        plots_dir: Directory to save plots
        model_name: Name of the model
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities
        X: Original features (for visualization)
        
    Returns:
        List of saved plot paths
    """
    os.makedirs(plots_dir, exist_ok=True)
    saved_plots = []
    
    # Confusion matrix
    cm_path = os.path.join(plots_dir, f'{model_name}_confusion_matrix.png')
    plot_confusion_matrix(y_true, y_pred, save_path=cm_path)
    saved_plots.append(cm_path)
    plt.close()
    
    if y_proba is not None:
        # ROC curves
        roc_path = os.path.join(plots_dir, f'{model_name}_roc_curves.png')
        plot_roc_per_class(y_true, y_proba, save_path=roc_path)
        saved_plots.append(roc_path)
        plt.close()
        
        # Calibration curve
        cal_path = os.path.join(plots_dir, f'{model_name}_calibration.png')
        plot_calibration_curve(y_true, y_proba, save_path=cal_path)
        saved_plots.append(cal_path)
        plt.close()
    
    if X is not None:
        # Misclassified examples
        misc_path = os.path.join(plots_dir, f'{model_name}_misclassified.png')
        plot_misclassified_examples(X, y_true, y_pred, y_proba, save_path=misc_path)
        saved_plots.append(misc_path)
        plt.close()
        
        # PCA variance (if X has enough features)
        if X.shape[1] > 50:
            pca_path = os.path.join(plots_dir, f'{model_name}_pca_variance.png')
            plot_pca_explained_variance(X, save_path=pca_path)
            saved_plots.append(pca_path)
            plt.close()
    
    logger.info(f"Saved {len(saved_plots)} plots for {model_name}")
    return saved_plots


if __name__ == "__main__":
    # Test the module
    print("Testing eval_viz.py...")
    
    # Generate dummy data
    np.random.seed(42)
    n_samples = 1000
    n_classes = 10
    
    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = np.random.randint(0, n_classes, n_samples)
    y_proba = np.random.dirichlet(np.ones(n_classes), n_samples)
    
    # Test evaluation
    metrics = evaluate(y_true, y_pred, y_proba)
    print(f"Metrics: {list(metrics.keys())}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    
    # Test plotting (without saving)
    fig = plot_confusion_matrix(y_true, y_pred)
    plt.close(fig)
    
    print("eval_viz.py test completed!")