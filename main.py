import os
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from Data_utils import (
    AlphaGenomeDataset,
    Evo2Dataset,
    SpliceBERTDataset,
    GPNMSADataset,
    MultiModalDataset,
)
from models import (
    DCNN_MLP,
    DCNN_SpliceBERT,
    CNN_SpliceBERT,
    CNN,
    TextCNN,
    GateFusion_MLP_earlystop,
    GateFusion,
    GateFusion_MLP_5floder,
    GateFusion_MLP_5floder_new,
    TokenCNNEncoder,
    TextCNNEncoder,
    GateFusion_MLP_try,
)

from train import (
    train_BCEWithLogitsLoss,
    train_SupCon_BCEWithLogitsLoss,
    extract_features,
    train_SupCon_decoupling,
    train_mlp_classifier,
    train_SupCon_BCEWithLogitsLoss_5fold,
    train_SupCon_BCEWithLogitsLoss_fixed_epoch,
    train_SupCon_BCEWithLogitsLoss_fixed_epoch_search_a
)
import random
from torch.utils.data import DataLoader, random_split, TensorDataset
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score, precision_score, recall_score, f1_score
import copy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_evo2(
    train_pth="./dataset/Evo2_train.pth",
    max_len=128,
    batch_size=32,
    lr=1e-3,
    weight_decay=1e-4,
    max_epochs=50,
    patience=8,
    save_path="./checkpoint/cnn_evo2_best.pt",
    seed=2,
    val_ratio=0.2,
):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    dataset = Evo2Dataset(train_pth, max_len=max_len)
    _, sequence_length, feature_dim = dataset.X.shape

    X_all = torch.tensor(dataset.X, dtype=torch.float32)
    y_all = torch.tensor(dataset.y, dtype=torch.long)

    full_set = TensorDataset(X_all, y_all)
    n_train = int((1.0 - val_ratio) * len(full_set))
    n_val = len(full_set) - n_train
    train_set, val_set = random_split(full_set, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    model = CNN(input_dim=feature_dim, sequence_length=sequence_length).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    def compute_auc(y_true, y_prob):
        if len(np.unique(y_true)) < 2:
            return 0.5
        return roc_auc_score(y_true, y_prob)

    best_val_auc = 0.0
    early_stop_counter = 0

    for epoch in range(max_epochs):
        model.train()
        train_loss = 0.0
        train_probs, train_labels = [], []
        for inputs, labels in train_loader:
            inputs = inputs.to(DEVICE, dtype=torch.float32)
            labels = labels.to(DEVICE, dtype=torch.long)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_probs.extend(
                torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            )
            train_labels.extend(labels.cpu().numpy())
        train_loss /= len(train_loader)
        train_auc = compute_auc(train_labels, train_probs)

        model.eval()
        val_probs, val_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(DEVICE, dtype=torch.float32)
                logits = model(inputs)
                probs = torch.softmax(logits, dim=1)[:, 1]
                val_probs.extend(probs.cpu().numpy())
                val_labels.extend(labels.numpy())

        val_auc = compute_auc(val_labels, val_probs)
        scheduler.step(val_auc)
        print(
            f"[Evo2 Epoch {epoch + 1:03d}] Train Loss: {train_loss:.4f} "
            f"| Train AUC: {train_auc:.4f} | Val AUC: {val_auc:.4f}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), save_path)
            early_stop_counter = 0
            print(f"[INFO] Evo2 best model saved (Val AUC: {val_auc:.4f})")
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print("[INFO] Evo2 early stopping triggered.")
                break
    print("Evo2 training completed")


EVO2_FEATURE_DIM = 128


def extract_evo2_features(
    train_pth="./dataset/Evo2_train.pth",
    test_pth="./dataset/Evo2_test.pth",
    max_len=128,
    batch_size=32,
    checkpoint_path="./checkpoint/cnn_evo2_best.pt",
    output_dir="./hidden_layer",
    input_dim=4096,
):
    model = CNN(input_dim=input_dim, sequence_length=max_len).to(DEVICE)
    model.load_state_dict(torch.load(
        checkpoint_path, map_location=DEVICE, weights_only=True
    ))
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    print(f"[INFO] Evo2 intermediate feature dimension: {model.feat_dim}")

    def extract(pth_path, save_prefix):
        dataset = Evo2Dataset(pth_path, max_len=max_len)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        sequence_dict = {}
        idx = 0
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(DEVICE, dtype=torch.float32)
                sequence_feat = model(x, mode="feature").cpu().numpy()
                for feature in sequence_feat:
                    sequence_dict[dataset.keys[idx]] = feature
                    idx += 1
        torch.save(sequence_dict, os.path.join(output_dir, f"{save_prefix}_sequence.pth"))
        print(f"{save_prefix} feature extraction completed (dim={sequence_feat.shape[-1]}, n={len(sequence_dict)})")

    extract(train_pth, "evo2_train")
    extract(test_pth, "evo2_test")


def train_splicebert():
    import random
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.model_selection import train_test_split

    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    set_seed(42)

    dataset = SpliceBERTDataset("./Dataset/SpliceBERT_train.pth", max_len=512)
    X_all, y_all = dataset.X, dataset.y

    num_samples, sequence_length, feature_dim = X_all.shape
    X_train, X_val, y_train, y_val = train_test_split(
        X_all, y_all,
        test_size=0.2,
        random_state=42,
        stratify=y_all
    )

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)
    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=32,
        shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_val_tensor, y_val_tensor),
        batch_size=32,
        shuffle=False
    )
    model = CNN_SpliceBERT(
        input_dim=feature_dim,
        sequence_length=sequence_length
    ).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=1e-4
    )
    num_epochs = 100
    best_val_loss = float("inf")
    patience = 10
    patience_counter = 0
    for epoch in range(num_epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE, dtype=torch.float32).reshape(-1)
            optimizer.zero_grad()
            outputs = model(inputs).squeeze(-1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE, dtype=torch.float32).reshape(-1)

                outputs = model(inputs).squeeze(-1)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(f"[Epoch {epoch + 1:03d}] Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "./checkpoint/cnn_splice_best.pt")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break
    print(" SpliceBERT training completed")



def extract_splicebert_features():
    model = CNN_SpliceBERT(input_dim=512, sequence_length=512).to(DEVICE)
    model.load_state_dict(torch.load("./checkpoint/cnn_splice_best.pt", map_location=DEVICE, weights_only=True))
    model.eval()
    def extract(pth_path, save_prefix):
        dataset = SpliceBERTDataset(pth_path, max_len=512)
        loader = DataLoader(dataset, batch_size=32, shuffle=False)
        keys = dataset.keys
        residue_dict = {}
        sequence_dict = {}
        idx = 0
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(DEVICE, non_blocking=True)
                feat_residue, feat_sequence = model(x, mode="both")
                feat_residue = feat_residue.cpu().numpy()
                feat_sequence = feat_sequence.cpu().numpy()

                batch_size = feat_sequence.shape[0]
                for i in range(batch_size):
                    key = keys[idx]
                    residue_dict[key] = feat_residue[i]
                    sequence_dict[key] = feat_sequence[i]
                    idx += 1

        torch.save(sequence_dict, f"./hidden_layer/{save_prefix}_sequence.pth")
        print(f"✔ {save_prefix} feature extraction completed")
    extract("./Dataset/SpliceBERT_train.pth", "splice_train")
    extract("./Dataset/SpliceBERT_test.pth", "splice_test")


def train_gpnmsa():
    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    set_seed(42)
    dataset = GPNMSADataset("./Dataset/GPN_MSA_train.pth")
    X_all, y_all = dataset.X, dataset.y
    num_samples, sequence_length, feature_dim = X_all.shape
    X_train, X_val, y_train, y_val = train_test_split(
        X_all, y_all,
        test_size=0.2,
        random_state=42,
        stratify=y_all
    )
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=32,
        shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_val_tensor, y_val_tensor),
        batch_size=32,
        shuffle=False
    )
    model = TextCNN(
        input_dim=feature_dim,
        sequence_length=sequence_length
    ).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=1e-4
    )
    num_epochs = 100
    best_val_loss = float("inf")
    patience = 10
    patience_counter = 0
    for epoch in range(num_epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        print(f"[Epoch {epoch + 1:03d}] Val Loss: {val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "./checkpoint/textcnn_best.pt")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break
    print(" GPN-MSA training completed")
    return None


def extract_gpnmsa_features():
    model = TextCNN(input_dim=768, sequence_length=128).to(DEVICE)
    model.load_state_dict(torch.load("./checkpoint/textcnn_best.pt", weights_only=True))
    model.eval()
    def extract(pth_path, save_prefix):
        dataset = GPNMSADataset(pth_path)
        loader = DataLoader(dataset, batch_size=32, shuffle=False)
        keys = dataset.keys
        residue_dict = {}
        sequence_dict = {}
        idx = 0
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(DEVICE, non_blocking=True)
                feat_residue, feat_sequence = model(x, mode="both")
                feat_residue = feat_residue.cpu().numpy()
                feat_sequence = feat_sequence.cpu().numpy()

                batch_size = feat_sequence.shape[0]
                for i in range(batch_size):
                    key = keys[idx]
                    residue_dict[key] = feat_residue[i]
                    sequence_dict[key] = feat_sequence[i]
                    idx += 1
        torch.save(sequence_dict, f"./hidden_layer/{save_prefix}_sequence.pth")
        print(f" {save_prefix} feature extraction completed")
    extract("./Dataset/GPN_MSA_train.pth", "gpn_train")
    extract("./Dataset/GPN_MSA_test.pth", "gpn_test")



def file_exists(path):
    return os.path.exists(path)

def all_files_exist(file_list):
    return all(os.path.exists(f) for f in file_list)

def Feature_AUG_Model():
    print("Evo2 Stage")
    cnn_ckpt = "./checkpoint/cnn_evo2_best.pt"
    if file_exists(cnn_ckpt):
        print("CNN_Evo2 already exists, skipping training")
    else:
        print("→ Start training CNN_Evo2")
        train_evo2()
    evo2_feature_files = [
        "./hidden_layer/evo2_train_sequence.pth",
        "./hidden_layer/evo2_test_sequence.pth",
    ]
    if all_files_exist(evo2_feature_files):
        print("Evo2 features already exist, skipping extraction")
    else:
        print("→ Extracting Evo2 features")
        extract_evo2_features()

    print("\nSpliceBERT Stage")
    cnn_ckpt = "./checkpoint/cnn_splice_best.pt"
    if file_exists(cnn_ckpt):
        print("DCNN already exists, skipping training")
    else:
        print("→ Start training DCNN")
        train_splicebert()
    splice_feature_files = [
        "./hidden_layer/splice_train_sequence.pth",
        "./hidden_layer/splice_test_sequence.pth",
    ]
    if all_files_exist(splice_feature_files):
        print("SpliceBERT features already exist, skipping extraction")
    else:
        print("→ Extracting SpliceBERT features")
        extract_splicebert_features()

    print("\nGPN-MSA Stage")
    textcnn_ckpt = "./checkpoint/textcnn_best.pt"
    if file_exists(textcnn_ckpt):
        print("TextCNN already exists, skipping training")
    else:
        print("→ Start training TextCNN")
        train_gpnmsa()
    gpn_feature_files = [
        "./hidden_layer/gpn_train_sequence.pth",
        "./hidden_layer/gpn_test_sequence.pth",
    ]
    if all_files_exist(gpn_feature_files):
        print("GPN-MSA features already exist, skipping extraction")
    else:
        print("→ Extracting GPN-MSA features")
        extract_gpnmsa_features()


def main():
    os.makedirs("./checkpoint", exist_ok=True)
    os.makedirs("./hidden_layer", exist_ok=True)
    RUN_FEATURE_PIPELINE = True
    if RUN_FEATURE_PIPELINE:
        Feature_AUG_Model()
    else:
        print("Proceeding directly to model training")
    paths = {
        "evo2_train_seq": "./hidden_layer/evo2_train_sequence.pth",
        "splice_train_seq": "./hidden_layer/splice_train_sequence.pth",
        "gpn_train_seq": "./hidden_layer/gpn_train_sequence.pth",

        "evo2_test_seq": "./hidden_layer/evo2_test_sequence.pth",
        "splice_test_seq": "./hidden_layer/splice_test_sequence.pth",
        "gpn_test_seq": "./hidden_layer/gpn_test_sequence.pth",
    }

    evo2_train = torch.load(paths["evo2_train_seq"], map_location="cpu", weights_only=False)
    splice_train = torch.load(paths["splice_train_seq"], map_location="cpu", weights_only=False)
    gpn_train = torch.load(paths["gpn_train_seq"], map_location="cpu", weights_only=False)

    evo2_test = torch.load(paths["evo2_test_seq"], map_location="cpu", weights_only=False)
    splice_test = torch.load(paths["splice_test_seq"], map_location="cpu", weights_only=False)
    gpn_test = torch.load(paths["gpn_test_seq"], map_location="cpu", weights_only=False)

    def _feat_dim(d):
        return int(np.asarray(next(iter(d.values()))).shape[-1])

    dims = {
        "evo2": _feat_dim(evo2_train),
        "splice": _feat_dim(splice_train),
        "gpn": _feat_dim(gpn_train),
    }
    print(f"[INFO] Fusion input dimensions: {dims}")
    if dims["evo2"] != EVO2_FEATURE_DIM:
        raise ValueError(
            f"Evo2 feature dimension {dims['evo2']} is inconsistent with EVO2_FEATURE_DIM="
            f"{EVO2_FEATURE_DIM}; please rerun extract_evo2_features() "
            f"or update EVO2_FEATURE_DIM accordingly"
        )

    train_dataset = MultiModalDataset(
        evo2_train, splice_train, gpn_train
    )

    test_dataset = MultiModalDataset(
        evo2_test, splice_test, gpn_test
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False
    )
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GateFusion_MLP_5floder_new(evo2_dim=EVO2_FEATURE_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    train_SupCon_BCEWithLogitsLoss_fixed_epoch(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        device=device,
        fixed_epochs= 4,
        temperature= 0.20
    )


if __name__ == "__main__":
    main()