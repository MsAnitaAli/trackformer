# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
JRDB Subset wrapper which combines sequences to a dataset.
"""
from torch.utils.data import Dataset
from .jrdb_subset_sequence import JRDBSubsetSequence # modified according to class name 

class JRDBSubsetWrapper(Dataset): # list all used  seq here
    """A Wrapper for the JRDBSubsetSequence class to return multiple sequences."""

    def __init__(self, split: str, **kwargs) -> None:
        """Initializes all sequences for the requested split."""

        train_sequences = [
            'cubberly-auditorium-2019-04-22_1_image0', 'jordan-hall-2019-04-22_0_image0',
        ]

        val_sequences = [
            'cubberly-auditorium-2019-04-22_1_image2' , 'jordan-hall-2019-04-22_0_image2',           
        ]

        test_sequences = [
            'cubberly-auditorium-2019-04-22_1_image4', 'jordan-hall-2019-04-22_0_image4',
             
        ]

        if split == "TRAIN":
            sequences = train_sequences
        elif split == "VAL":
            sequences = val_sequences
        elif split == "TEST":
            sequences = test_sequences
        elif split == "ALL":
            sequences = train_sequences + val_sequences + test_sequences
        elif split in train_sequences + val_sequences + test_sequences:
            sequences = [split]
        else:
            raise NotImplementedError(
                f"JRDB_Subset split or sequence '{split}' not available."  # error handling attached here
            )

        self._data = []
        for seq in sequences:
            self._data.append(
                JRDBSubsetSequence(seq_name=seq, dets=None, **kwargs) # modified for full sequence
            )

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int):
        return self._data[idx]

