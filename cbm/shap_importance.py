import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os
import argparse

from model import XtoCtoY, XtoC, FC, SideChannelXtoC, CtoY
from utils import MolDataset

def load_data(data_folder: str, data_type: str = "mutag", pred: bool = False) -> dict:
    
    train_df = pd.read_csv(os.path.join(data_folder, f"train_{data_type}.csv"))
    val_df = pd.read_csv(os.path.join(data_folder, f"val_{data_type}.csv"))
    test_df = pd.read_csv(os.path.join(data_folder, f"test_{data_type}.csv"))

    train_dataset = MolDataset(train_df)
    val_dataset = MolDataset(val_df)
    test_dataset = MolDataset(test_df)

    data_dict = {"train": DataLoader(train_dataset, batch_size = 32, shuffle = True),
                "val": DataLoader(val_dataset, batch_size = 32, shuffle = False),
                "test": DataLoader(test_dataset, batch_size = 32, shuffle = False)
                }

    if pred:
        pred_df = pd.read_csv(os.path.join(data_folder, "test_pred_test_predfile.csv"))
        pred_dataset = MolDataset(pred_df, drop_cols = ["Drug_ID", "Y", "Y pred"])
        data_dict["pred"] = DataLoader(pred_dataset, batch_size = 32, shuffle = False)
    
    return data_dict

def get_shap_vals(train_df: pd.DataFrame, test_df: pd.DataFrame, model: CtoY, drop_cols: list = ["Drug_ID", "Drug", "Y"], sigmoid = False):

    X_train = train_df.drop(columns = drop_cols)
    X_test = test_df.drop(columns = drop_cols)

    # set model to eval mode
    model.eval()

    # get data
    feature_names = test_df.drop(columns = drop_cols).columns.to_list()

    # define prediction function
    def predict_fn(x) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float32)
        with torch.no_grad():
            x_t = torch.from_numpy(x_arr)
            preds_raw = model(x_t)
            preds = preds_raw.squeeze(-1).detach().cpu().numpy()
            if sigmoid:
                sigmoid_fn = nn.Sigmoid()
                probs = sigmoid_fn(preds_raw)
                return probs.squeeze(-1).detach().cpu().numpy()
        return preds

    background = shap.maskers.Independent(X_train, max_samples = 200)
    explainer = shap.Explainer(model = predict_fn, masker = background, feature_names = feature_names)
    shap_values = explainer(X_test[:200])

    return shap_values

def get_mean_importances(shap_values, num_concepts, sc_out_dim) -> tuple[int, int]:
    
    cbm_values = shap_values.values[:, :num_concepts]
    sc_values = shap_values.values[:, num_concepts:]

    assert sc_values.shape[1] == sc_out_dim, "wrong CBM vs. SC output dims"

    return np.mean(cbm_values), np.mean(sc_values)

def main(args):

    # extract CtoY model from full CBM
    cbm = torch.load(args.model_path, weights_only = False, map_location = torch.device("cpu"))
    MODEL = cbm.c2y

    # load data
    train_df = pd.read_csv(os.path.join(args.data_dir, f"train_{args.data_type}.csv"))
    val_df = pd.read_csv(os.path.join(args.data_dir, f"val_{args.data_type}.csv"))
    test_df = pd.read_csv(os.path.join(args.data_dir, f"test_{args.data_type}.csv"))
    pred_df = pd.read_csv(os.path.join(args.data_dir, "test_pred_test_predfile.csv"))

    # get SHAP values
    shap_vals = get_shap_vals(pred_df, pred_df, MODEL, drop_cols = ["Drug_ID", "Y", "Y pred"], sigmoid = True)

    # get SHAP visualisations
    fig_bar = plt.figure()
    shap.plots.bar(shap_vals, max_display = args.num_concepts + args.sc_out_dim, show = False)
    fig_bar.savefig(f"{args.outfolder}/bar.png", bbox_inches = "tight")
    fig_beeswarm = plt.figure()
    shap.plots.beeswarm(shap_vals, max_display = args.num_concepts + args.sc_out_dim, show = False)
    fig_beeswarm.savefig(f"{args.outfolder}/beeswarm.png", bbox_inches = "tight")

    # get average SHAP values for CBM vs. SC importance
    cbm_mean, sc_mean = get_mean_importances(shap_vals, args.num_concepts, args.sc_out_dim)
    with open(f"{args.outfolder}/scores.txt", "w", encoding = "utf-8") as out:
        out.write(f"cbm mean = {cbm_mean}\n")
        out.write(f"sc mean = {sc_mean}")
    


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type = str, help = "path to input data directory")
    ap.add_argument("--data-type", type = str, help = "name of dataset")
    ap.add_argument("--model-path", type = str, help = "path to CBM model file")
    ap.add_argument("--encoder-path", type = str, help = "path to encoder model file")
    ap.add_argument("--num-concepts", type = int, nargs = "?", default = 15, help = "number of known concepts")
    ap.add_argument("--sc-out-dim", type = int, nargs = "?", default = 6, help = "number of unknown concepts in SC")
    ap.add_argument("--outfolder", type = str, nargs = "?", default = "shap_importance_out", help = "folder to save results in")
    args = ap.parse_args()

    main(args)