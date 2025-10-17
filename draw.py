import torch
import matplotlib.pyplot as plt
import numpy as np
import random
import argparse
import matplotlib

matplotlib.use("TkAgg")
from os.path import join as osj

from model import MODEL_MAPPING
from train import seed_everything, read_dataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=".\\models\\interaction", help="Path to the model file")
    args = parser.parse_args()

    return args


def main(args):
    training_args = torch.load(osj(args.model_path, "args.bin"))

    # load dataset
    seed_everything(training_args)
    X_train, y_train, X_test, y_test = read_dataset(".\\data\\甲烷.xlsx")
    print(X_train.shape, y_train.shape)
    print(training_args.model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device

    batch_size, seq_len, in_features = X_train.shape
    out_features = y_train.shape[-1]

    # Load the PyTorch MLP model
    model_cls = MODEL_MAPPING[training_args.model]
    if training_args.model in ["encoder", "interaction"]:
        model = model_cls(
            seq_len=seq_len,
            in_features=in_features,
            hidden_size=training_args.hidden_size,
            num_layers=training_args.num_layers,
            out_features=out_features,
        )
    else:
        in_features = seq_len
        model = model_cls(
            in_features=in_features,
            hidden_size=training_args.hidden_size,
            num_layers=training_args.num_layers,
            out_features=out_features,
        )
    model.load_state_dict(torch.load(osj(args.model_path, f"{training_args.model}.pth"), map_location="cpu"))
    model = model.to(args.device)
    model.eval()

    # Make predictions using the model
    X_train = torch.from_numpy(X_train).float().to(args.device)
    y_train = torch.from_numpy(y_train).float().to(args.device)
    X_test = torch.from_numpy(X_test).float().to(args.device)
    y_test = torch.from_numpy(y_test).float().to(args.device)

    with torch.no_grad():
        y_train_pred = model(X_train)
        y_test_pred = model(X_test)
    train_loss = torch.nn.functional.mse_loss(y_train_pred, y_train)
    train_r2 = 1 - train_loss / torch.var(y_train)
    test_loss = torch.nn.functional.mse_loss(y_test_pred, y_test)
    test_r2 = 1 - test_loss / torch.var(y_test)

    y_train_pred = y_train_pred.cpu().numpy()
    y_test_pred = y_test_pred.cpu().numpy()
    y_train = y_train.cpu().numpy()
    y_test = y_test.cpu().numpy()

    train_ads_power = y_train[:, 0]
    train_ads_power_pred = y_train_pred[:, 0]
    test_ads_power = y_test[:, 0]
    test_ads_power_pred = y_test_pred[:, 0]

    train_barrier = y_train[:, 2]
    train_barrier_pred = y_train_pred[:, 2]
    test_barrier = y_test[:, 2]
    test_barrier_pred = y_test_pred[:, 2]
    
    print(train_ads_power)
    print(train_ads_power_pred)
    # Plot Train Predictions

    print("staring plot 1")
    # ax1 = plt.subplot(121)
    # train_r2保留两位小
    plt.scatter(x=train_ads_power, y=train_ads_power_pred, marker='o', facecolor='none', edgecolors="b", label=f'Train R2={train_r2.item():.2f}')
    plt.scatter(x=test_ads_power, y=test_ads_power_pred, marker='v', facecolor='none', edgecolors="r", label=f'Test R2={test_r2.item():.2f}')
    plt.plot(list(range(2)), list(range(2)), linestyle='--', color='black')
    plt.xlabel('True Adsorption Energy')
    plt.ylabel('Predicted Adsorption Energy')
    plt.legend()
    plt.title(f'{training_args.model} Adsorption Energy')
    plt.savefig(osj(args.model_path, f"{training_args.model}_predictions_energy.png"))
    plt.show()
    plt.close()

    # Plot Test Predictions
    print("staring plot 2")
    # ax2 = plt.subplot(122)
    plt.scatter(x=train_barrier, y=train_barrier_pred, marker='o', facecolor='none', edgecolors="b", label=f'Train R2={train_r2.item():.2f}')
    plt.scatter(x=test_barrier, y=test_barrier_pred, marker='v', facecolor='none', edgecolors="r", label=f'Test R2={test_r2.item():.2f}')
    plt.plot(list(range(4)), list(range(4)), linestyle='--', color='black')
    plt.xlabel('True Activation Barrier')
    plt.ylabel('Predicted Activation Barrier')
    plt.legend()
    plt.title(f'{training_args.model} Activation Barrier')
    plt.show()
    plt.savefig(osj(args.model_path, f"{training_args.model}_predictions_barrier.png"))

    # # Plot y=x line
    # sns.scatterplot(x=y_train, y=y_train, ax=axes[2])
    # axes[2].set_xlabel('True Values')
    # axes[2].set_ylabel('Predicted Values')
    # axes[2].set_title('y=x')
    # print("staring plot 3")
    # plt.tight_layout()
    # plt.savefig(osj(args.model_path, f"{training_args.model}_predictions.png"))
    # plt.show()
    print(f"saving at {osj(args.model_path)}")
    


if __name__ == "__main__":
    args = parse_args()
    main(args)