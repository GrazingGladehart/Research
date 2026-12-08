import torch
from datasets import load_dataset


def read_data(self):

    p = 'shakespeare.txt'
    print('Reading data from:', p)
    with open(p,'r',encoding='utf-8') as f:
        text = f.read()

    print('Character length of dataset:',len(text))

    chars = sorted(list(set(text)))
    self.vocab_size = len(chars)

    # Create char,i encodings
    itoc = {i:c for i,c in enumerate(chars)}
    ctoi = {c:i for i,c in enumerate(chars)}
    self.encode = lambda x: [ctoi[c] for c in x]
    self.decode = lambda x: ''.join([itoc[i] for i in x])

    # Encode and Split Text
    data = torch.tensor(self.encode(text), dtype=torch.long)
    n = int(0.9*len(data))
    self.train_data = data[:n]
    self.test_data = data[n:]


ds = load_dataset("alignment-science/ihy-sft-dataset")
print(type(ds))
print(ds[0:3])