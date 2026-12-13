from pathlib import Path
import torch


class Shakespeare:
    data_path = Path(__file__).resolve().with_name("shakespeare.txt")

    with data_path.open("r", encoding="utf-8") as file:
        text = file.read()

    chars = sorted(set(text))
    vocab_size = len(chars)
    # Encode and Split Text
    itoc = dict(enumerate(chars))
    ctoi = {char: index for index, char in itoc.items()}

    @staticmethod
    def encode(value: str) -> list[int]:
        return [Shakespeare.ctoi[char] for char in value]

    @staticmethod
    def decode(indices: list[int]) -> str:
        return "".join(Shakespeare.itoc[index] for index in indices)
    
    data = torch.tensor(list(map(ctoi.__getitem__, text)), dtype=torch.long)

    split_index = int(0.9 * len(data))
    train_data = data[:split_index]
    test_data = data[split_index:]
    


def load_ihateyou_dataset():
    from datasets import load_dataset

    return load_dataset("alignment-science/ihy-sft-dataset")
