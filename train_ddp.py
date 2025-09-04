import os
import torch
import random
import mlflow
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms
from torch.nn.parallel import DistributedDataParallel as DDP

# from dotenv import load_dotenv
import os

# load_dotenv()

subscription_id = os.getenv("SUBSCRIPTION_ID")
resource_group = os.getenv("RESOURCE_GROUP")
workspace = os.getenv("WORKSPACE_NAME")

# Training cluster
train_compute = os.getenv("TRAIN_COMPUTE_NAME")
train_vm_size = os.getenv("TRAIN_VM_SIZE")
train_min_nodes = int(os.getenv("TRAIN_MIN_NODES", 0))
train_max_nodes = int(os.getenv("TRAIN_MAX_NODES", 2))

# Model + Endpoint
model_name = os.getenv("MODEL_NAME")
model_file = os.getenv("MODEL_FILE")
endpoint_name = os.getenv("ENDPOINT_NAME")
deployment_name = os.getenv("DEPLOYMENT_NAME")

batch_size = int(os.getenv("BATCH_SIZE", 32))
epochs = int(os.getenv("EPOCHS", 20))
lr = float(os.getenv("LR", 0.001))


mlflow.autolog()

img_height, img_width = 72, 128
num_classes = 4

def setup():
    dist.init_process_group(backend="nccl", init_method="env://")
    return int(os.environ["LOCAL_RANK"])

def cleanup():
    dist.destroy_process_group()

class CNN(nn.Module):
    def __init__(self, num_classes):
        super(CNN, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * (img_height // 8) * (img_width // 8), 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)

def main(data_dir: str):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    local_rank = setup()
    # device = torch.device("cuda")
    torch.cuda.set_device(local_rank)
    print(f"[Rank {dist.get_rank()} | Local Rank {local_rank}] sees {torch.cuda.device_count()} GPUs")
    device = torch.device(f"cuda:{local_rank}")

    print(f"[Rank {dist.get_rank()}] Training on data: {data_dir}")

    transform = transforms.Compose([
        transforms.Resize((img_height, img_width)),
        transforms.ToTensor(),
    ])

    full_dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, sampler=val_sampler)

    model = CNN(num_classes=num_classes).to(device)
    # model = DDP(model, device_ids=[local_rank])
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        train_sampler.set_epoch(epoch)

        model.train()
        total_loss, total_correct = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            total_correct += (outputs.argmax(1) == labels).sum().item()

        train_loss_tensor = torch.tensor(total_loss, device=device)
        train_correct_tensor = torch.tensor(total_correct, device=device)
        train_samples_tensor = torch.tensor(len(train_dataset), device=device)

        dist.all_reduce(train_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(train_correct_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(train_samples_tensor, op=dist.ReduceOp.SUM)

        train_loss = train_loss_tensor.item() / train_samples_tensor.item()
        train_acc = train_correct_tensor.item() / train_samples_tensor.item()

        model.eval()
        val_loss, val_correct, val_samples = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_samples += images.size(0)

        val_loss_tensor = torch.tensor(val_loss, device=device)
        val_correct_tensor = torch.tensor(val_correct, device=device)
        val_samples_tensor = torch.tensor(val_samples, device=device)

        dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_correct_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_samples_tensor, op=dist.ReduceOp.SUM)

        val_loss = (val_loss_tensor.item() / val_samples_tensor.item())
        val_acc = (val_correct_tensor.item() / val_samples_tensor.item())

        if dist.get_rank() == 0:
            print(f"Epoch {epoch+1}/{epochs} "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_acc", train_acc, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_acc", val_acc, step=epoch)

    if dist.get_rank() == 0:
        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        model_path = os.path.join(output_dir, args.model_file)
        torch.save(model.module.state_dict(), model_path)
        mlflow.log_artifact(model_path)
        print(f"Model saved to {model_path}")
        print("Training completed, cleaning up...")
        
    cleanup()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/mnt/inputs/data")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--model_file", type=str, default=os.getenv("MODEL_FILE", "satellite_cnn_ddp.pth"))
    args = parser.parse_args()

    main(args.data_dir)


    

    
