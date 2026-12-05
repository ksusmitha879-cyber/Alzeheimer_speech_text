import torch
from transformers import AutoModel

class TextEncoder(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.bert = AutoModel.from_pretrained(
            "bert-base-uncased"
        )

    def forward(self, input_ids, attention_mask):

        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        return output.last_hidden_state