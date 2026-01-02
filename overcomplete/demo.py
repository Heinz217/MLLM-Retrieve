import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import Qwen2VLForConditionalGeneration
from models.standard_sae import StandardSAE, StandardSAEConfig

class RandomTokenDataset(Dataset):
    def __init__(self, vocab_size=50257, seq_len=128, n_samples=50):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.n_samples = n_samples

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        tokens = torch.randint(0, self.vocab_size, (self.seq_len,))
        return tokens


dataset = RandomTokenDataset()
loader = DataLoader(dataset, batch_size=2, shuffle=True)


model_path = "/root/autodl-tmp/Qwen2-VL-7B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

model = Qwen2VLForConditionalGeneration.from_pretrained(model_path)
model.to(device)
model.eval()  # 仅做激活捕获

hook_name = "model.language_model.layers.27.mlp.up_proj"
activations = {}


def hook_fn(module, input, output):
    activations[hook_name] = output


# 注册 hook
for name, module_ in model.named_modules():
    if name == hook_name:
        module_.register_forward_hook(hook_fn)
        print(f"Hook registered: {name}")
        break

sample_tokens = next(iter(loader)).to(device)
with torch.no_grad():
    _ = model(sample_tokens)
x = activations[hook_name]  # [batch, seq_len, hidden_dim]
d_in = x.shape[-1]
print(f"SAE input dim: {d_in}")

cfg = StandardSAEConfig(d_in=d_in, d_sae=1024)
sae = StandardSAE(cfg).to(device)
optimizer = torch.optim.Adam(sae.parameters(), lr=1e-3)
l1_lambda = 1e-4

for epoch in range(20):
    for tokens in loader:
        tokens = tokens.to(device)
        with torch.no_grad():
            _ = model(tokens)
            x = activations[hook_name]  # [batch, seq_len, hidden_dim]
            x = x.view(-1, x.shape[-1])  # 展平，每个 token 一个样本

        optimizer.zero_grad()
        x_hat, z = sae(x)
        loss = F.mse_loss(x_hat, x) + l1_lambda * torch.mean(torch.abs(z))
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1} done, last loss: {loss.item():.6f}")

print("SAE training test completed!")
