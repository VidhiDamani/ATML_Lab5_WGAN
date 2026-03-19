import torch
import os
import sys
sys.path.append(os.path.dirname(__file__))

from generator import Generator
from torchvision.utils import save_image

os.makedirs("../outputs/images", exist_ok=True)

# Load saved model
checkpoint = torch.load("../outputs/wgan_final.pt", map_location="cpu")
G = Generator(latent_dim=checkpoint["latent_dim"])
G.load_state_dict(checkpoint["G_state"])
G.eval()

print("Model loaded successfully!")

# Generate 64 new images
noise = torch.randn(64, checkpoint["latent_dim"])
with torch.no_grad():
    samples = (G(noise) + 1) / 2

save_image(samples, "../outputs/images/generated_final.png", nrow=8)
print("Generated image saved to outputs/images/generated_final.png")