import os
import random as rd
import numpy as np
import torch
from torch.utils.data import Dataset


def set_seed(seed: int):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["PYTHONHASHSEED"] = str(seed)
    rd.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

class MolDataset(Dataset):
    def __init__(self, df, drop_cols: list = ["Drug_ID", "Drug", "Y"]):
        self.X = df.drop(columns = drop_cols)
        self.Y = df["Y"]

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, idx):
        x = torch.tensor(self.X.iloc[idx].values.astype(float), dtype = torch.float)
        y = torch.tensor(self.Y.iloc[idx], dtype = torch.float)
        return {"x": x,
                "y": y}