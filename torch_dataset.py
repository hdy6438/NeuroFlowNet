import os

import torch
from torch.utils.data import Dataset


class EEG2iEEG(Dataset):
    def __init__(self, path, full_data=False):
        self.path = path
        self.file_list = os.listdir(self.path)
        sample = torch.load(os.path.join(self.path, self.file_list[0]))
        self.iEEG_channel = sample['iEEG'].shape[0]
        self.ScalpEEG__channel = sample['ScalpEEG'].shape[0]

        self.striEEGLabels = sample['striEEGLabels']
        self.strScalpEEGLabels = sample['strScalpEEGLabels']


        self.full_data = full_data

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, item):
        datapath = os.path.join(self.path, self.file_list[item])
        data = torch.load(datapath)

        iEEG = data['iEEG']
        ScalpEEG = data['ScalpEEG']

        if not self.full_data:
            return ScalpEEG, iEEG

        else:
            iEEG_std = data['iEEG_std']
            iEEG_mean = data['iEEG_mean']

            ScalpEEG_std = data['ScalpEEG_std']
            ScalpEEG_mean = data['ScalpEEG_mean']

            return ScalpEEG, iEEG, iEEG_std, iEEG_mean, ScalpEEG_std, ScalpEEG_mean


if __name__ == "__main__":
    for i in  ["S1","S2","S3","S4","S5","S6","S7","S9"]:
        dataset = EEG2iEEG(f"data_preprocessed/{i}/train", full_data=False)
        print(i)
        print(dataset.iEEG_channel,dataset.striEEGLabels)
        print(dataset.ScalpEEG__channel,dataset.strScalpEEGLabels)
        print("********************")

