import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# =========================
# MODELO: CONDITIONAL VAE
# =========================

class ConditionalEncoder(nn.Module):
    def __init__(self, input_channels, num_classes, latent_dim):
        super().__init__()

        self.conv1 = nn.Conv2d(input_channels + num_classes, 32, 4, 2, 1)
        self.conv2 = nn.Conv2d(32, 64, 4, 2, 1)
        self.conv3 = nn.Conv2d(64, 128, 4, 2, 1)

        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(128 * 3 * 3, latent_dim)
        self.fc_logvar = nn.Linear(128 * 3 * 3, latent_dim)

    def forward(self, x, labels):
        labels = labels.view(labels.size(0), labels.size(1), 1, 1)
        labels = labels.expand(-1, -1, x.size(2), x.size(3))
        x = torch.cat([x, labels], dim=1)

        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))

        x = self.flatten(x)
        return self.fc_mu(x), self.fc_logvar(x)


class ConditionalDecoder(nn.Module):
    def __init__(self, latent_dim, num_classes, output_channels):
        super().__init__()

        self.fc = nn.Linear(latent_dim + num_classes, 128 * 3 * 3)

        self.deconv1 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.deconv2 = nn.ConvTranspose2d(64, 32, 4, 2, 0)
        self.deconv3 = nn.ConvTranspose2d(32, output_channels, 4, 2, 1)

    def forward(self, z, labels):
        z = torch.cat([z, labels], dim=1)
        x = self.fc(z)
        x = x.view(-1, 128, 3, 3)

        x = torch.relu(self.deconv1(x))
        x = torch.relu(self.deconv2(x))
        return torch.sigmoid(self.deconv3(x))


class CVAE(nn.Module):
    def __init__(self, input_channels, num_classes, latent_dim):
        super().__init__()
        self.encoder = ConditionalEncoder(input_channels, num_classes, latent_dim)
        self.decoder = ConditionalDecoder(latent_dim, num_classes, input_channels)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, labels):
        mu, logvar = self.encoder(x, labels)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z, labels), mu, logvar


# =========================
# FUNÇÕES AUXILIARES
# =========================

def loss_function(recon_x, x, mu, logvar):
    recon_loss = nn.functional.binary_cross_entropy(recon_x, x, reduction="sum")
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss


def one_hot(labels, num_classes, device):
    return torch.eye(num_classes, device=device)[labels]


# =========================
# TREINAMENTO
# =========================

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(
        root=args.data_dir,
        train=True,
        download=True,
        transform=transform
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )

    model = CVAE(
        input_channels=1,
        num_classes=args.num_classes,
        latent_dim=args.latent_dim
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    model.train()

    for epoch in range(args.epochs):
        total_loss = 0
        for data, labels in train_loader:
            data = data.to(device)
            labels = one_hot(labels, args.num_classes, device)

            optimizer.zero_grad()
            recon, mu, logvar = model(data, labels)
            loss = loss_function(recon, data, mu, logvar)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch [{epoch+1}/{args.epochs}] - Loss: {total_loss / len(train_loader.dataset):.4f}")
    # Salvar modelo
    os.makedirs(args.model_dir, exist_ok=True)
    torch.save(
        model.decoder.state_dict(),
        os.path.join(args.model_dir, "decoder.pth")
    )
# =========================
# ENTRY POINT
# =========================


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--latent_dim", type=int, default=120)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)

    # Parâmetros do SageMaker
    parser.add_argument("--data_dir", type=str, default=os.environ["SM_CHANNEL_TRAINING"])
    parser.add_argument("--model_dir", type=str, default=os.environ["SM_MODEL_DIR"])

    args = parser.parse_args()
    train(args)