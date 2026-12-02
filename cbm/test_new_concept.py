import pandas as pd 
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, jaccard_score, f1_score
import argparse
import os
import json
import matplotlib.pyplot as plt

from rdkit.Chem.rdmolfiles import MolFromSmiles, MolFromSmarts

from model import CtoY
from utils import MolDataset, set_seed

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def check_mol(smiles: str, substructures: dict) -> dict:
    """
    Check a single molecule for substructures.
    """

    mol = MolFromSmiles(smiles)
    if not mol:
        return {name: 0 for name in substructures}

    return_dict = {
        name: 1 if mol.HasSubstructMatch(MolFromSmarts(smarts)) else 0 for name, smarts in substructures.items()
    }

    if return_dict == {}:
        return {name: pd.NA for name in substructures}

    return return_dict

def annotate(df: pd.DataFrame, substructures: dict) -> pd.DataFrame:
    """
    Add columns for learned substructures to dataframe and annotate each molecule with its substructures.
    """

    df_anno = pd.DataFrame(df["Drug"].apply(check_mol, args = (substructures,)).tolist())
    df_anno.index = df.index    # match indices of both dataframes
    return pd.concat([df, df_anno], axis = 1)


def train_c2y(train_df: pd.DataFrame, input_dim: int, output_dir: str, num_epochs: int, model_name: str) -> CtoY:

    # load data
    train_dataset = MolDataset(train_df)
    data = DataLoader(train_dataset, batch_size = 32, shuffle = True)

    # instantiate model + define loss + optimiser
    model = CtoY(input_dim = input_dim)
    optimiser = torch.optim.Adam([p for p in model.parameters() if p.requires_grad == True], lr = 2e-3)
    loss = nn.BCEWithLogitsLoss()
    sigmoid = nn.Sigmoid()

    # train model
    best_acc_score = -1.0
    for i in range(num_epochs):
        model.train()

        y_true_list = []
        y_pred_list = []
        for batch in data:
            optimiser.zero_grad()

            # backpropagation
            y_logits = model(batch["x"])
            y_loss = loss(y_logits.squeeze(), batch["y"].squeeze())
            y_loss.backward()
            optimiser.step()

            # prediction
            y_probs = sigmoid(y_logits)
            y_pred_list.extend((y_probs.squeeze().cpu() > 0.5).float())
            y_true_list.extend(batch["y"].cpu())

        y_acc = accuracy_score(y_true_list, y_pred_list)
        if y_acc > best_acc_score:
            best_acc_score = y_acc
            torch.save(model, f"{output_dir}/CtoY_{model_name}_concepts.pth")

    return model

def evaluate_c2y(test_df: pd.DataFrame, model: CtoY) -> dict:

    # load data
    train_dataset = MolDataset(test_df)
    data = DataLoader(train_dataset, batch_size = 32, shuffle = True)

    sigmoid = nn.Sigmoid()
    
    model.eval()
    with torch.no_grad():
        y_true_list = []
        y_pred_list = []
        for batch in data:

            y_logits = model(batch["x"])
            y_probs = sigmoid(y_logits)
            y_pred_list.extend((y_probs.squeeze().cpu() > 0.5).float())
            y_true_list.extend(batch["y"].cpu())

    return {
        "accuracy" : accuracy_score(y_true_list, y_pred_list),
        "auroc" : roc_auc_score(y_true_list, y_pred_list),
        "jaccard" : jaccard_score(y_true_list, y_pred_list, zero_division = 0.0),
        "f1" : f1_score(y_true_list, y_pred_list, zero_division = 0)
    }

def plot_comparison(old_metrics: dict, new_metrics: dict):

    metrics = list(old_metrics.keys())
    l = len(metrics)

    fig, ax = plt.subplots(1, l, figsize = (6*l, 5), layout = "constrained")

    for i in range(l):
        m = metrics[i]
        ax[i].set_xlabel("concept set")
        ax[i].set_ylabel(m)
        ax[i].grid(visible = True, axis = "y")

        names = ["old", "new"]
        scores = [old_metrics[m], new_metrics[m]]
        colours = ["lightpink", "lightblue"]
        ax[i].bar(names, scores, color = colours)

    return fig


def main(args):

    # load dataset
    print("loading data...")
    train_df = pd.read_csv(os.path.join(args.data_dir, f"train_{args.data_type}.csv"))
    test_df =  pd.read_csv(os.path.join(args.data_dir, f"test_{args.data_type}.csv"))

    # train C-Y model on "old" dataset
    print("training old model...")
    old_model = train_c2y(train_df, input_dim = args.num_old_concepts, output_dir = args.out_dir, num_epochs = args.num_epochs, model_name = "old")
    old_metrics = evaluate_c2y(test_df, old_model)

    # load new concepts
    concept_path = os.path.join(args.data_dir, args.new_concepts)
    with open(concept_path, "r", encoding = "utf-8") as f:
        new_concepts = json.load(f)

    # annotate dataset with new concepts
    print("annotating new concepts...")
    train_df_new = annotate(train_df, new_concepts)
    test_df_new = annotate(test_df, new_concepts)

    # train C-Y model on "new" dataset (with added concepts)
    print("training new model...")
    new_model = train_c2y(train_df_new, input_dim = args.num_old_concepts + args.num_new_concepts, output_dir = args.out_dir, num_epochs = args.num_epochs, model_name = "new")
    new_metrics = evaluate_c2y(test_df_new, new_model)

    # compare performance of both concept sets
    print("plotting...")
    compar_fig = plot_comparison(old_metrics, new_metrics)
    outpath = os.path.join(args.out_dir, "comparison.png")
    compar_fig.savefig(outpath, dpi = 300)



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type = str, help = "directory containing dataset with concept annotations")
    ap.add_argument("--data-type", type = str, help = "name of dataset")
    ap.add_argument("--new-concepts", type = str, help = "path to json files with new concepts (to be tested)")
    ap.add_argument("--num-old-concepts", type = int, nargs = "?", default = 15, help = "number of old concepts")
    ap.add_argument("--num-new-concepts", type = int, nargs = "?", default = 1, help = "number of new concepts (to be tested)")
    ap.add_argument("--num-epochs", type = int, nargs = "?", default = 100, help = "how many epochs of model training")
    ap.add_argument("--out-dir", type = str, help = "path to directory to save models to")
    ap.add_argument("--seed", type = int, nargs = "?", default = 27)
    args = ap.parse_args()

    set_seed(args.seed)

    main(args)