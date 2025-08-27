import os
import json
import base64
import requests
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient

from dotenv import load_dotenv
import os

load_dotenv()

subscription_id = os.getenv("SUBSCRIPTION_ID")
resource_group = os.getenv("RESOURCE_GROUP")
workspace = os.getenv("WORKSPACE_NAME")

# Model + Endpoint
model_name = os.getenv("MODEL_NAME")
endpoint_name = os.getenv("ENDPOINT_NAME")
deployment_name = os.getenv("DEPLOYMENT_NAME")
endpoint_region = os.getenv("ENDPOINT_REGION", "centralus")


ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id,
    resource_group,
    workspace,
)

keys = ml_client.online_endpoints.get_keys(endpoint_name)
api_key = keys.primary_key

endpoint_url = f"https://{endpoint_name}.{endpoint_region}.inference.ml.azure.com/score"
test_data_dir = os.getenv("TEST_DATA_DIR")

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}

# Same order as in your score.py
class_names = ["cloudy", "desert", "green_area", "water"]

y_true = []
y_pred = []

# Walk through test_data
for label in os.listdir(test_data_dir):
    label_path = os.path.join(test_data_dir, label)
    if not os.path.isdir(label_path):
        continue

    for img_file in os.listdir(label_path):
        if not img_file.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        img_path = os.path.join(label_path, img_file)

        with open(img_path, "rb") as f:
            img_bytes = f.read()
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")

        payload = json.dumps({"image_bytes": img_b64})

        try:
            response = requests.post(endpoint_url, headers=headers, data=payload)
            result = response.json()

            true_idx = class_names.index(label)
            pred_class = result.get("prediction")
            pred_idx = class_names.index(pred_class) if pred_class in class_names else -1

            y_true.append(true_idx)
            y_pred.append(pred_idx)

            print(f"[{img_file}] True: {label}, Pred: {pred_class}")

        except Exception as e:
            print(f"Error with {img_file}: {e}")

# ===== Evaluation =====
print("=" * 50)
acc = np.mean(np.array(y_true) == np.array(y_pred)) * 100
print(f"Overall Accuracy: {acc:.2f}%")

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
print(cm)

# Pretty print
print("\nConfusion Matrix (labeled):")
print("     " + "  ".join(f"{c[:7]:>7}" for c in class_names))
for i, row in enumerate(cm):
    print(f"{class_names[i][:7]:>7} {row}")
