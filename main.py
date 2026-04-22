import argparse
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

warnings.filterwarnings("ignore", category=UserWarning)

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("training.log"),
    ],
)
logger = logging.getLogger(__name__)

# Constants
BERT_MODEL_NAME: str = "google-bert/bert-base-uncased"
N_QUBITS: int = 4  # Number of qubits in the quantum circuit
N_QLAYERS: int = 2  # Number of variational quantum layers
BERT_HIDDEN_DIM: int = 768  # BERT base hidden dimension
QUANTUM_INPUT_DIM: int = N_QUBITS  # Classical layer compress to this size
SEED: int = 42

# ========================================================================
# Data Loading & Validation
# ========================================================================


def validate_dataframe(df: pd.DataFrame, text_col: str, label_col: str) -> None:
    """
    Validate that the DataFrame has required columns and no fully empty rows.

    Args:
        df: Input DataFrame to validate.
        text_col: Name of the column containing text data.
        label_col: Name of the column containing class labels.

    Raises:
        ValueError: If required columns are missing or DataFrame is empty.
    """
    if df.empty:
        raise ValueError("DataFrame is empty. Check your CSV file.")

    missing_cols = {text_col, label_col} - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing columns in CSV: {missing_cols}. Available columns: {list(df.columns)}"
        )

    null_text = df[text_col].isnull().sum()
    if null_text > 0:
        logger.warning(
            "Found %d null values in '%s'. Dropping them.", null_text, text_col
        )

    null_label = df[label_col].isnull().sum()
    if null_label > 0:
        raise ValueError(
            f"Found {null_label} null values in label column '{label_col}'. Please clean your data before training."
        )


def load_and_preprocess(
    csv_path: str,
    text_col: str,
    label_col: str,
    max_samples: Optional[int] = None,
) -> Tuple[List[str], np.ndarray, List[str]]:
    """
    Load CSV data, clean text, encode labels.

    Args:
        csv_path: Path to the CSV file.
        text_col: Name of the text column.
        label_col: Name of the label column.
        max_samples: If provided, subsample the dataset to this many rows.

    Returns:
        A tuple of:
            - texts: List of cleaned text strings.
            - labels: Integer-encoded label array.
            - class_names: List of original class name strings (aligned to label indices).

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: On data validation failures.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    logger.info("Loading data from %s", csv_path)
    df = pd.read_csv(csv_path)

    validate_dataframe(df, text_col, label_col)

    # Drop rows with missing text; label NaN already raised above
    df = df.dropna(subset=[text_col]).reset_index(drop=True)

    # Basic text cleaning: strip whitespace, remove empty strings
    df[text_col] = df[text_col].astype(str).str.strip()
    df = df[df[text_col].str.len() > 0].reset_index(drop=True)

    if max_samples and max_samples < len(df):
        logger.info("Subsampling dataset to %d rows.", max_samples)
        df = df.sample(n=max_samples, random_state=SEED).reset_index(drop=True)

    texts: List[str] = df[text_col].tolist()

    # Encode string labels to integers
    encoder = LabelEncoder()
    labels: np.ndarray = encoder.fit_transform(df[label_col].astype(str))
    class_names: List[str] = list(encoder.classes_)

    # Log class distribution
    unique, counts = np.unique(labels, return_counts=True)
    for cls_idx, cnt in zip(unique, counts):
        logger.info(" Class '%s': %d samples", class_names[cls_idx], cnt)

    logger.info("Dataset loaded: %d samples, %d classes.", len(texts), len(class_names))
    return texts, labels, class_names


# ========================================================================
# PyTorch Dataset
# ========================================================================


def build_dataset(
    texts: List[str],
    labels: np.ndarray,
    tokenizer,
    max_length: int = 128,
) -> Dataset:
    """
    Create a tokenised PyTorch Dataset from raw texts and labels.

    Args:
        texts: List of input strings.
        labels: Integer label array aligned with texts.
        tokenizer: HuggingFace tokenizer instance.
        max_length: Maximum token sequence length (longer inputs are truncated).

    Returns:
        A PyTorch Dataset whose __getitem__ yields
        { 'input_ids', 'attention_mask', 'label' }.
    """

    class _NewsDataset(Dataset):
        """Internal dataset - tokenises on construction for speed."""

        def __init__(
            self, texts: List[str], labels: np.ndarray, tokenizer, max_length: int
        ):
            self.labels = torch.tensor(labels, dtype=torch.long)
            # Batch-tokenise all texts at once
            encoding = tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            self.input_ids = encoding["input_ids"]
            self.attention_mask = encoding["attention_mask"]

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
            return {
                "input_ids": self.input_ids[idx],
                "attention_mask": self.attention_mask[idx],
                "label": self.labels[idx],
            }

    return _NewsDataset(texts, labels, tokenizer, max_length)


# ========================================================================
# Quantum Circuit
# ========================================================================


def make_quantum_device(n_qubits: int = N_QUBITS) -> qml.device:
    """
    Instantiate a PennyLane default.qubit simulation device.

    Args:
        n_qubits: Number of qubits.

    Returns:
        A PennyLane device ready for circuit execution.
    """
    return qml.device("default.qubit", wires=n_qubits)


def build_quantum_circuit(n_qubits: int = N_QUBITS, n_layers: int = N_QLAYERS):
    """
    Construct a variational quantum circuit and wrap it as a Torch layer.

    The circuit encodes classical inputs via AngleEmbedding, then applies
    StronglyEntanglingLayers for expressibility and returns Pauli-Z
    expectation values as the quantum output vector.

    Args:
        n_qubits: Number of qubits (must match QUANTUM_INPUT_DIM).
        n_layers: Number of variational entangling layers.

    Returns:
        A `qml.qnn.TorchLayer` that accepts a (batch, n_qubits) tensor
        and outputs a (batch, n_qubits) tensor of expectation values.
    """
    dev = make_quantum_device(n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs: torch.Tensor, weights: torch.Tensor) -> List[torch.Tensor]:
        """
        Variational quantum circuit.

        Args:
            inputs: Classical input angles, shape (n_qubits,).
            weights: Trainable parameters for StronglyEntanglingLayers, shape (n_layers, n_qubits, 3).

        Returns:
            List of Pauli-Z expectation values - one per qubit.
        """
        # Encode classical data as rotation angles on each qubit
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        # Apply strongly-entangling variational layers
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        # Measure expectation value of Z operator on each qubit
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    # Weight shape required by StronglyEntanglingLayers
    weight_shapes = {"weights": (n_layers, n_qubits, 3)}

    torch_layer = qml.qnn.TorchLayer(circuit, weight_shapes)
    logger.info("Quantum circuit built: %d qubits, %d layers.", n_qubits, n_layers)
    return torch_layer


# ========================================================================
# Models
# ========================================================================


def build_quantum_bert(
    num_classes: int,
    n_qubits: int = N_QUBITS,
    n_qlayers: int = N_QLAYERS,
    freeze_bert: bool = True,
) -> nn.Module:
    """
    Build the Quantum Transfer Learning BERT model.

    Architecture:
        BERT (frozen by default) -> Linear(768, n_qubits) -> Tanh -> QuantumLayer(n_qubits) -> Linear(n_qubits, num_classes)

    The quantum layers sits between the classical compression layer and the
    final classifier, allowing quantum-classical hybrid gradient flow.

    Args:
        num_classes: Number of output categories.
        n_qubits: Number of qubits - also the bottleneck dimension.
        n_qlayers: Number of variational quantum layers.
        freeze_bert: If True, BERT weights are frozen during training (standard transfer learning approach).

    Returns:
        An `nn.Module` implementing the quantum BERT classifier.
    """

    class _QuantumBERT(nn.Module):
        """Quantum Transfer Learning BERT classifier."""

        def __init__(self):
            super().__init__()

            # Load pre-trained Turkish BERT
            self.bert = AutoModel.from_pretrained(BERT_MODEL_NAME)

            if freeze_bert:
                # Freeze all BERT parameters - only quantum & head layers learn
                for param in self.bert.parameters():
                    param.requires_grad = False

            # Compress BERT [CLS] representation down to qubit dimension
            self.pre_net = nn.Sequential(
                nn.Linear(BERT_HIDDEN_DIM, n_qubits),
                nn.Tanh(),  # Tanh keeps values in [-1, 1], suitable for angle encoding
            )

            # Variational quantum circuit layer
            self.quantum_layer = build_quantum_circuit(n_qubits, n_qlayers)

            # Final linear head maps quantum outputs to class scores
            self.post_net = nn.Linear(n_qubits, num_classes)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            """
            Forward pass through quantum BERT.

            Args:
                input_ids: Tokenised input IDs, shape (batch, seq_len).
                attention_mask: Attention mask, shape (batch, seq_len).

            Returns:
                Logits tensor, shape (batch, num_classes).
            """
            # Extract [CLS] token embedding from BERT
            bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            cls_embed = bert_out.last_hidden_state[:, 0, :]  # (batch, 768)

            # Compress to qubit-compatible dimensionality
            x = self.pre_net(cls_embed)  # (batch, n_qubits)

            # Pass each sample through the quantum circuit (PennyLane handles batch via vmap)
            x = self.quantum_layer(x)  # (batch, n_qubits)

            # Classify using linear head
            logits = self.post_net(x)  # (batch, num_classes)
            return logits

    return _QuantumBERT()


def build_classical_bert(
    num_classes: int,
    freeze_bert: bool = True,
) -> nn.Module:
    """
    Build a classical BERT classifier for comparison against the quantum model.

    Architecture:
        BERT (frozen by default)  ->  Dropout(0.1)  ->  Linear(768, num_classes)

    This is the standard fine-tuning baseline widely used in NLP benchmarks.

    Args:
        num_classes: Number of output categories.
        freeze_bert: If True, BERT weights are frozen during training.

    Returns:
        An `nn.Module` implementing the classical BERT classifier.
    """

    class _ClassicalBERT(nn.Module):
        """Classical BERT classifier (Transfer Learning baseline)."""

        def __init__(self):
            super().__init__()
            self.bert = AutoModel.from_pretrained(BERT_MODEL_NAME)

            if freeze_bert:
                for param in self.bert.parameters():
                    param.requires_grad = False

            # Single-layer classification head with dropout regularisation
            self.classifier = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(BERT_HIDDEN_DIM, num_classes),
            )

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            """
            Forward pass through classical BERT.

            Args:
                input_ids: Tokenised input IDs, shape (batch, seq_len).
                attention_mask: Attention mask, shape (batch, seq_len).

            Returns:
                Logits tensor, shape (batch, num_classes).
            """
            bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            cls_embed = bert_out.last_hidden_state[:, 0, :]  # (batch, 768)
            return self.classifier(cls_embed)

    return _ClassicalBERT()


# ========================================================================
# Training & Evaluation
# ========================================================================


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """
    Run one full training epoch.

    Args:
        model: The neural network to train.
        loader: DataLoader yielding batches of { 'input_ids', 'attention_mask', 'label' }.
        criterion: Loss function.
        optimizer: Optimizer instance.
        device: CPU or CUDA device.

    Returns:
        Mean training loss over all batches in the epoch.
    """
    model.train()
    total_loss = 0.0

    for batch_idx, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping prevents exploding gradients (common in quantum layers)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        total_loss += loss.item()

        if (batch_idx + 1) % 10 == 0:
            logger.info(
                " Batch %d/%d | Loss: %.4f", batch_idx + 1, len(loader), loss.item()
            )

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run inference on a DataLoader and return ground-truth and predicted labels.

    Args:
        model: The neural network to evaluate.
        loader: DataLoader to iterate over.
        device: CPU or CUDA device.

    Returns:
        A tuple of (all_true_labels, all_predicted_labels) as numpy arrays.
    """
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].numpy()

        logits = model(input_ids, attention_mask)
        preds = logits.argmax(dim=-1).cpu().numpy()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    return np.array(all_labels), np.array(all_preds)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, float]:
    """
    Compute classification metrics from true and predicted labels.

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        class_names: Human-readable names aligned to label indices.

    Returns:
        Dictionary with keys: balanced_accuracy, precision_macro,
        recall_macro, f1_macro.
    """
    metrics = {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }

    logger.info("  Balanced Accuracy : %.4f", metrics["balanced_accuracy"])
    logger.info("  Precision (macro)  : %.4f", metrics["precision_macro"])
    logger.info("  Recall (macro)     : %.4f", metrics["recall_macro"])
    logger.info("  F1 (macro)         : %.4f", metrics["f1_macro"])

    return metrics


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    model_name: str,
) -> Tuple[List[float], Dict[str, float], np.ndarray, np.ndarray]:
    """
    Full training loop: trains a model and evaluates on the validation set.

    Args:
        model: The model to train.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation/test data.
        device: CPU or CUDA device.
        epochs: Number of training epochs.
        lr: Peak learning rate for the optimiser.
        model_name: Friendly name used in log messages.

    Returns:
        A tuple of:
            - epoch_losses: Per-epoch mean training loss.
            - final_metrics: Evaluation metrics dict after the final epoch.
            - y_true: Ground-truth labels on validation set.
            - y_pred: Predicted labels on validation set.
    """
    model.to(device)

    # Use AdamW — weight decay helps prevent overfitting in fine-tuning
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-2,
    )
    # Cosine annealing gives a smooth LR decay without manual scheduling
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    epoch_losses: List[float] = []

    for epoch in range(1, epochs + 1):
        logger.info("=== [%s] Epoch %d/%d ===", model_name, epoch, epochs)

        avg_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        epoch_losses.append(avg_loss)

        logger.info(
            "  Train Loss: %.4f | LR: %.2e", avg_loss, scheduler.get_last_lr()[0]
        )

    # Final evaluation on the validation set
    logger.info("--- [%s] Final Evaluation ---", model_name)
    y_true, y_pred = evaluate(model, val_loader, device)
    # class_names retrieved externally; only compute_metrics uses them for logging
    final_metrics = compute_metrics(y_true, y_pred, [])

    return epoch_losses, final_metrics, y_true, y_pred


# ===========================================================================
# Plotting
# ===========================================================================


def plot_results(
    quantum_losses: List[float],
    classical_losses: List[float],
    quantum_metrics: Dict[str, float],
    classical_metrics: Dict[str, float],
    q_y_true: np.ndarray,
    q_y_pred: np.ndarray,
    c_y_true: np.ndarray,
    c_y_pred: np.ndarray,
    class_names: List[str],
    save_path: str = "results.png",
) -> None:
    """
    Generate and save a comprehensive results dashboard.

    The figure contains:
        - Training loss curves (quantum vs classical).
        - Bar chart comparing all evaluation metrics.
        - Confusion matrix for the quantum model.
        - Confusion matrix for the classical model.

    Args:
        quantum_losses: Per-epoch train losses for the quantum model.
        classical_losses: Per-epoch train losses for the classical model.
        quantum_metrics: Evaluation metrics dict for the quantum model.
        classical_metrics: Evaluation metrics dict for the classical model.
        q_y_true: Ground-truth labels for the quantum model evaluation.
        q_y_pred: Predicted labels for the quantum model evaluation.
        c_y_true: Ground-truth labels for the classical model evaluation.
        c_y_pred: Predicted labels for the classical model evaluation.
        class_names: Human-readable class names aligned to label indices.
        save_path: File path where the figure is saved (PNG).
    """
    # Use a dark professional theme
    plt.style.use("dark_background")

    # Colour palette — consistent across all sub-plots
    quantum_colour = "#00E5FF"  # Cyan for quantum
    classical_colour = "#FF6B6B"  # Coral for classical
    accent = "#FFD700"  # Gold for highlights

    fig = plt.figure(figsize=(20, 14), facecolor="#0D1117")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ------------------------------------------------------------------ #
    #  Panel 1: Training loss curves
    # ------------------------------------------------------------------ #
    ax_loss = fig.add_subplot(gs[0, 0])
    epochs_range = range(1, len(quantum_losses) + 1)
    ax_loss.plot(
        epochs_range,
        quantum_losses,
        "o-",
        color=quantum_colour,
        linewidth=2,
        markersize=5,
        label="Quantum BERT",
    )
    ax_loss.plot(
        epochs_range,
        classical_losses,
        "s--",
        color=classical_colour,
        linewidth=2,
        markersize=5,
        label="Classical BERT",
    )
    ax_loss.set_title("Training Loss Curve", color="white", fontsize=13, pad=10)
    ax_loss.set_xlabel("Epoch", color="#AAAAAA")
    ax_loss.set_ylabel("Cross-Entropy Loss", color="#AAAAAA")
    ax_loss.legend(facecolor="#1C2333", labelcolor="white", fontsize=9)
    ax_loss.tick_params(colors="#AAAAAA")
    ax_loss.set_facecolor("#1C2333")
    for spine in ax_loss.spines.values():
        spine.set_edgecolor("#333333")

    # ------------------------------------------------------------------ #
    #  Panel 2: Metrics comparison bar chart
    # ------------------------------------------------------------------ #
    ax_metrics = fig.add_subplot(gs[0, 1:])  # Span two columns

    metric_labels = [
        "Balanced\nAccuracy",
        "Precision\n(Macro)",
        "Recall\n(Macro)",
        "F1\n(Macro)",
    ]
    metric_keys = ["balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]

    q_vals = [quantum_metrics[k] for k in metric_keys]
    c_vals = [classical_metrics[k] for k in metric_keys]

    x = np.arange(len(metric_labels))
    bar_width = 0.35

    bars_q = ax_metrics.bar(
        x - bar_width / 2,
        q_vals,
        bar_width,
        label="Quantum BERT",
        color=quantum_colour,
        alpha=0.85,
    )
    bars_c = ax_metrics.bar(
        x + bar_width / 2,
        c_vals,
        bar_width,
        label="Classical BERT",
        color=classical_colour,
        alpha=0.85,
    )

    # Annotate bar values
    for bar in (*bars_q, *bars_c):
        height = bar.get_height()
        ax_metrics.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.005,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            color="white",
            fontsize=8,
        )

    ax_metrics.set_xticks(x)
    ax_metrics.set_xticklabels(metric_labels, color="#AAAAAA", fontsize=9)
    ax_metrics.set_ylim(0, 1.12)
    ax_metrics.set_title(
        "Evaluation Metrics Comparison", color="white", fontsize=13, pad=10
    )
    ax_metrics.set_ylabel("Score", color="#AAAAAA")
    ax_metrics.legend(facecolor="#1C2333", labelcolor="white", fontsize=9)
    ax_metrics.tick_params(colors="#AAAAAA")
    ax_metrics.set_facecolor("#1C2333")
    # Horizontal reference lines at common threshold values
    for ref in [0.25, 0.5, 0.75, 1.0]:
        ax_metrics.axhline(ref, color="#333333", linewidth=0.6, linestyle=":")
    for spine in ax_metrics.spines.values():
        spine.set_edgecolor("#333333")

    # ------------------------------------------------------------------ #
    #  Panel 3: Confusion matrix — Quantum BERT
    # ------------------------------------------------------------------ #
    ax_cm_q = fig.add_subplot(gs[1, 0:2])
    cm_q = confusion_matrix(q_y_true, q_y_pred)
    disp_q = ConfusionMatrixDisplay(confusion_matrix=cm_q, display_labels=class_names)
    disp_q.plot(ax=ax_cm_q, colorbar=False, cmap="Blues", xticks_rotation=45)
    ax_cm_q.set_title(
        "Confusion Matrix — Quantum BERT", color="white", fontsize=12, pad=10
    )
    ax_cm_q.tick_params(colors="#AAAAAA", labelsize=8)
    ax_cm_q.set_xlabel("Predicted Label", color="#AAAAAA")
    ax_cm_q.set_ylabel("True Label", color="#AAAAAA")
    ax_cm_q.set_facecolor("#1C2333")
    # Make text inside cells readable on dark background
    for text in ax_cm_q.texts:
        text.set_color("white")

    # ------------------------------------------------------------------ #
    #  Panel 4: Confusion matrix — Classical BERT
    # ------------------------------------------------------------------ #
    ax_cm_c = fig.add_subplot(gs[1, 2])
    cm_c = confusion_matrix(c_y_true, c_y_pred)
    disp_c = ConfusionMatrixDisplay(confusion_matrix=cm_c, display_labels=class_names)
    disp_c.plot(ax=ax_cm_c, colorbar=False, cmap="Reds", xticks_rotation=45)
    ax_cm_c.set_title(
        "Confusion Matrix — Classical BERT", color="white", fontsize=12, pad=10
    )
    ax_cm_c.tick_params(colors="#AAAAAA", labelsize=8)
    ax_cm_c.set_xlabel("Predicted Label", color="#AAAAAA")
    ax_cm_c.set_ylabel("True Label", color="#AAAAAA")
    ax_cm_c.set_facecolor("#1C2333")
    for text in ax_cm_c.texts:
        text.set_color("white")

    # ------------------------------------------------------------------ #
    #  Figure title
    # ------------------------------------------------------------------ #
    fig.suptitle(
        "Quantum BERT vs Classical BERT — Turkish News Classification",
        fontsize=16,
        color=accent,
        y=0.98,
        fontweight="bold",
    )

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Results plot saved to %s", save_path)


def print_summary_table(
    quantum_metrics: Dict[str, float],
    classical_metrics: Dict[str, float],
) -> None:
    """
    Print a formatted comparison table to stdout.

    Args:
        quantum_metrics: Evaluation metrics for the quantum model.
        classical_metrics: Evaluation metrics for the classical model.
    """
    header = (
        f"{'Metric':<25} {'Quantum BERT':>15} {'Classical BERT':>16} {'Δ (Q-C)':>12}"
    )
    separator = "-" * len(header)

    print("\n" + separator)
    print("         MODEL COMPARISON SUMMARY")
    print(separator)
    print(header)
    print(separator)

    keys_labels = [
        ("balanced_accuracy", "Balanced Accuracy"),
        ("precision_macro", "Precision (Macro)"),
        ("recall_macro", "Recall (Macro)"),
        ("f1_macro", "F1 (Macro)"),
    ]

    for key, label in keys_labels:
        q_val = quantum_metrics[key]
        c_val = classical_metrics[key]
        delta = q_val - c_val
        sign = "+" if delta >= 0 else ""
        print(f"{label:<25} {q_val:>15.4f} {c_val:>16.4f} {sign}{delta:>11.4f}")

    print(separator + "\n")


# ===========================================================================
# Entry Point
# ===========================================================================


def main() -> None:
    """
    Parse arguments and orchestrate the full training pipeline.

    Raises:
        SystemExit: On argument parsing errors.
        FileNotFoundError: If the CSV path does not exist.
        ValueError: On data validation failures.
    """
    parser = argparse.ArgumentParser(
        description="Train Quantum BERT and Classical BERT on Turkish news classification."
    )
    parser.add_argument(
        "--csv_path", type=str, required=True, help="Path to the input CSV file."
    )
    parser.add_argument(
        "--text_col",
        type=str,
        default="text",
        help="Name of the text column in the CSV. (default: text)",
    )
    parser.add_argument(
        "--label_col",
        type=str,
        default="label",
        help="Name of the label column in the CSV. (default: label)",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="Max token sequence length. (default: 128)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Training batch size. Smaller is safer for quantum. (default: 8)",
    )
    parser.add_argument(
        "--epochs", type=int, default=5, help="Number of training epochs. (default: 5)"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="Peak learning rate. (default: 1e-3)"
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Fraction of data used for validation. (default: 0.2)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optionally subsample dataset to this many rows.",
    )
    parser.add_argument(
        "--n_qubits",
        type=int,
        default=N_QUBITS,
        help=f"Number of qubits. (default: {N_QUBITS})",
    )
    parser.add_argument(
        "--n_qlayers",
        type=int,
        default=N_QLAYERS,
        help=f"Number of variational quantum layers. (default: {N_QLAYERS})",
    )
    parser.add_argument(
        "--no_freeze_bert",
        action="store_true",
        help="If set, BERT weights are NOT frozen (full fine-tuning).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="Directory for saved plots and model checkpoints. (default: .)",
    )
    args = parser.parse_args()

    # Seed for reproducibility across torch, numpy, and python random
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    #  Load & split data
    # ------------------------------------------------------------------ #
    texts, labels, class_names = load_and_preprocess(
        args.csv_path, args.text_col, args.label_col, args.max_samples
    )
    num_classes = len(class_names)

    # Stratified split preserves class distribution in both subsets
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts,
        labels,
        test_size=args.test_size,
        random_state=SEED,
        stratify=labels,
    )
    logger.info("Train: %d | Val: %d", len(train_texts), len(val_texts))

    # ------------------------------------------------------------------ #
    #  Tokeniser (shared between both models)
    # ------------------------------------------------------------------ #
    logger.info("Loading tokeniser: %s", BERT_MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)

    train_dataset = build_dataset(train_texts, train_labels, tokenizer, args.max_length)
    val_dataset = build_dataset(val_texts, val_labels, tokenizer, args.max_length)

    # pin_memory speeds up CPU→GPU transfer when CUDA is available
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    freeze_bert = not args.no_freeze_bert

    # ------------------------------------------------------------------ #
    #  Train Quantum BERT
    # ------------------------------------------------------------------ #
    logger.info("\n========== QUANTUM BERT TRAINING ==========")
    q_model = build_quantum_bert(
        num_classes, args.n_qubits, args.n_qlayers, freeze_bert
    )

    q_losses, q_metrics, q_y_true, q_y_pred = train_model(
        q_model, train_loader, val_loader, device, args.epochs, args.lr, "Quantum BERT"
    )

    # Save quantum model checkpoint
    torch.save(q_model.state_dict(), output_dir / "quantum_bert.pt")
    logger.info("Quantum BERT checkpoint saved.")

    # ------------------------------------------------------------------ #
    #  Train Classical BERT
    # ------------------------------------------------------------------ #
    logger.info("\n========== CLASSICAL BERT TRAINING ==========")
    c_model = build_classical_bert(num_classes, freeze_bert)

    c_losses, c_metrics, c_y_true, c_y_pred = train_model(
        c_model,
        train_loader,
        val_loader,
        device,
        args.epochs,
        args.lr,
        "Classical BERT",
    )

    torch.save(c_model.state_dict(), output_dir / "classical_bert.pt")
    logger.info("Classical BERT checkpoint saved.")

    # ------------------------------------------------------------------ #
    #  Results
    # ------------------------------------------------------------------ #
    print_summary_table(q_metrics, c_metrics)

    plot_results(
        quantum_losses=q_losses,
        classical_losses=c_losses,
        quantum_metrics=q_metrics,
        classical_metrics=c_metrics,
        q_y_true=q_y_true,
        q_y_pred=q_y_pred,
        c_y_true=c_y_true,
        c_y_pred=c_y_pred,
        class_names=class_names,
        save_path=str(output_dir / "results.png"),
    )

    logger.info("All done. Check '%s' for saved outputs.", output_dir)


if __name__ == "__main__":
    main()
