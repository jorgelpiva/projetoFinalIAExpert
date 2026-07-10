import json
import torch
import torch.nn as nn
import numpy as np


class ConditionalDecoder(nn.Module):
    def __init__(self, latent_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(latent_dim + num_classes, 128 * 3 * 3)
        self.deconv1 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.deconv2 = nn.ConvTranspose2d(64, 32, 4, 2, 0)
        self.deconv3 = nn.ConvTranspose2d(32, 1, 4, 2, 1)

    def forward(self, z, labels):
        z = torch.cat([z, labels], dim=1)
        x = self.fc(z)
        x = x.view(-1, 128, 3, 3)
        x = torch.relu(self.deconv1(x))
        x = torch.relu(self.deconv2(x))
        return torch.sigmoid(self.deconv3(x))


def model_fn(model_dir):
    latent_dim = 120
    num_classes = 10

    decoder = ConditionalDecoder(latent_dim, num_classes)
    decoder.load_state_dict(
        torch.load(f"{model_dir}/decoder.pth", map_location="cpu")
    )
    decoder.eval()
    return decoder


def input_fn(request_body, request_content_type):
    data = json.loads(request_body)
    return int(data["label"])


def predict_fn(label, model):
    latent_dim = 120
    num_classes = 10

    z = torch.randn(1, latent_dim)
    label_one_hot = torch.eye(num_classes)[label].unsqueeze(0)

    with torch.no_grad():
        img = model(z, label_one_hot)

    return img.numpy()
