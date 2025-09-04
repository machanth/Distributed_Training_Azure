import json
import io
import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import base64  # for handling base64-encoded images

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

# Testing cluster
test_compute = os.getenv("TEST_COMPUTE_NAME")
test_vm_size = os.getenv("TEST_VM_SIZE")
test_min_nodes = int(os.getenv("TEST_MIN_NODES", 0))
test_max_nodes = int(os.getenv("TEST_MAX_NODES", 1))

# Model + Endpoint
model_name = os.getenv("MODEL_NAME")
model_file = os.getenv("MODEL_FILE")
endpoint_name = os.getenv("ENDPOINT_NAME")
deployment_name = os.getenv("DEPLOYMENT_NAME")


class CNN(nn.Module):
    def __init__(self, num_classes=4):
        super(CNN, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * (72 // 8) * (128 // 8), 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def init():
    global model, transform, class_names

    model_name = os.getenv("MODEL_NAME", "satellite_cnn")
    model_dir = os.getenv("AZUREML_MODEL_DIR", f"/var/azureml-app/azureml-models/{model_name}/1")
    model_subdir = os.path.join(model_dir, "model_dir")

    model_file = os.getenv("MODEL_FILE")
    if model_file and os.path.exists(os.path.join(model_subdir, model_file)):
        model_path = os.path.join(model_subdir, model_file)
    else:
        model_files = [f for f in os.listdir(model_subdir) if f.endswith(".pth")]
        if not model_files:
            raise RuntimeError(f"No .pth model file found in {model_subdir}")
        model_path = os.path.join(model_subdir, model_files[0])

    model = CNN(num_classes=4)
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((72, 128)),
        transforms.ToTensor(),
    ])

    # Your label order fake comment
    class_names = ["cloudy", "desert", "green_area", "water"]


def run(raw_data):
    try:
        data = json.loads(raw_data)

        if "image_bytes" not in data:
            return {"error": "No 'image_bytes' field in input JSON"}

        # decode base64 string into bytes
        image_bytes = base64.b64decode(data["image_bytes"])
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        input_tensor = transform(image).unsqueeze(0)
        outputs = model(input_tensor)
        _, predicted = torch.max(outputs, 1)

        predicted_class = class_names[predicted.item()]

        return {
            "prediction": predicted_class,
            "class_index": int(predicted.item())
        }

    except Exception as e:
        return {"error": str(e)}
