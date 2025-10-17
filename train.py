import argparse
import os
import pandas as pd
import torch
import random
import numpy as np

from tqdm import tqdm
from model import MODEL_MAPPING
from matplotlib import pyplot as plt
from os.path import join as osj
from torch.utils.tensorboard import SummaryWriter


os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

label_columns = ["吸附能1", "吸附能2", "能垒1", "能垒2"]
input_columns = ['dM1-N', 'dM2-N', 'PM1', 'PM2', 'AM1', 'AM2', 'MM1', 'MM2', 'RM1', 'RM2', 'ρM1', 'ρM2']


def read_dataset(file_path, train_size=0.7):
    df = pd.read_excel(file_path)
    
    # choose the columns 'x1', 'x2'
    y = df[label_columns].values
    X = df[input_columns].values
    ## normlize X
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    dataset = np.concatenate([X, y], axis=-1)

    # shuffle the dataset
    random.shuffle(dataset)

    # split the dataset
    train_size = int(train_size * len(dataset))
    train_data = dataset[:train_size]
    test_data = dataset[train_size:]

    X_train, y_train = train_data[:, :-4], train_data[:, -4:]
    X_test, y_test = test_data[:, :-4], test_data[:, -4:]
    X_train = X_train.reshape(-1, len(input_columns), 1)
    X_test = X_test.reshape(-1, len(input_columns), 1)

    return X_train, y_train, X_test, y_test


def train(args, model, X_train, y_train, X_test, y_test):
    model = model.to(args.device)
    X_train = torch.from_numpy(X_train).float().to(args.device)
    y_train = torch.from_numpy(y_train).float().to(args.device)
    X_test = torch.from_numpy(X_test).float().to(args.device)
    y_test = torch.from_numpy(y_test).float().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    logdir = osj(args.output_dir, "logs")
    if os.path.exists(logdir):
        os.system(f"rm -rf {logdir}")
    summary_writer = SummaryWriter(log_dir=logdir)

    # train model
    loss_metrics = {"train": [], "eval": []}
    r2_metrics = {"train": [], "eval": []}
    best_model = model
    best_r2 = -float("inf")
    for epoch in tqdm(range(args.epochs), desc="Epochs", total=args.epochs):
        model.train()
        # train the model
        optimizer.zero_grad()
        pred = model(X_train)
        loss = torch.nn.functional.mse_loss(pred, y_train)
        loss.backward()
        optimizer.step()
        # stat
        r2 = 1 - loss / torch.var(y_train)
        r2_metrics["train"].append(r2.item())
        loss_metrics["train"].append(loss.item())
        summary_writer.add_scalar("train/loss", loss.item(), epoch)
        summary_writer.add_scalar("train/r2", r2.item(), epoch)
        # eval
        model.eval()
        with torch.no_grad():
            pred = model(X_test)
            loss = torch.nn.functional.mse_loss(pred, y_test)
            # r2 score
            r2 = 1 - loss / torch.var(y_test)
            print(f"Epoch: {epoch}, Eval Loss: {loss.item()}, Eval R2: {r2.item()}")
            r2_metrics["eval"].append(r2.item())
            loss_metrics["eval"].append(loss.item())
            summary_writer.add_scalar("eval/loss", loss.item(), epoch)
            summary_writer.add_scalar("eval/r2", r2.item(), epoch)
        if r2 > best_r2:
            best_r2 = r2
            best_model = model
        
    return best_model, loss_metrics, r2_metrics


def plot(args, metrics, title):
    epoches = list(range(len(metrics["train"])))
    plt.plot(epoches, metrics["train"], label="train")
    plt.plot(epoches, metrics["eval"], label="eval")
    plt.xlabel("Epochs")
    plt.ylabel(title)
    plt.legend()
    plt.title(f"{args.model}: {title}")
    plt.savefig(osj(args.output_dir, f"{title}.png"))
    plt.close()


def seed_everything(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="encoder", choices=["encoder", "mlp", "interaction"])
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="models")
    args = parser.parse_args()
    
    args.output_dir = osj(args.output_dir, args.model)
    os.makedirs(args.output_dir, exist_ok=True)

    seed_everything(args)
    X_train, y_train, X_test, y_test = read_dataset(".\\data\\甲烷.xlsx")
    print(X_train.shape, y_train.shape)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device

    batch_size, seq_len, in_features = X_train.shape
    out_features = y_train.shape[-1]

    model_cls = MODEL_MAPPING[args.model]
    if args.model in ["encoder", "interaction"]:
        model = model_cls(
            seq_len=seq_len,
            in_features=in_features,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            out_features=out_features,
        )
    else:
        in_features = seq_len
        model = model_cls(
            in_features=in_features,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            out_features=out_features,
        )

    print("Model type:", args.model)
    print(model)
    print("Model is created successfully.")

    model, loss_metrics, r2_metrics = train(args, model, X_train, y_train, X_test, y_test)
    model = model.cpu()
    torch.save(model.state_dict(), osj(args.output_dir, f"{args.model}.pth"))
    torch.save(args, osj(args.output_dir, "args.bin"))
    plot(args, loss_metrics, "Loss")
    plot(args, r2_metrics, "R2")
    print("Training is done.")