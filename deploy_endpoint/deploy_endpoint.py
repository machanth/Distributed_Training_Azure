import time
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient
from azure.ai.ml.entities import ManagedOnlineEndpoint, ManagedOnlineDeployment, CodeConfiguration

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
test_environment = os.getenv("TEST_ENVIRONMENT")

# Model + Endpoint
model_name = os.getenv("MODEL_NAME")
endpoint_name = os.getenv("ENDPOINT_NAME")
deployment_name = os.getenv("DEPLOYMENT_NAME")

ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id,
    resource_group,
    workspace,
)

endpoint = ManagedOnlineEndpoint(
    name=endpoint_name,
    auth_mode="key"
)

ml_client.online_endpoints.begin_create_or_update(endpoint).result()
print(f"Created endpoint: {endpoint_name}")

latest_model = ml_client.models.list(name=model_name)
latest_version = max(int(m.version) for m in latest_model)
model_id = f"{model_name}:{latest_version}"
print(f"Using model: {model_id}")

deployment = ManagedOnlineDeployment(
    name=deployment_name,
    endpoint_name=endpoint_name,
    model=model_id,
    code_configuration=CodeConfiguration(code="./deploy_endpoint", scoring_script="score.py"),
    environment=test_environment,
    instance_type=test_vm_size,
    instance_count=1,
)

ml_client.online_deployments.begin_create_or_update(deployment).result()
print("Deployment created: satellite-deploy")

endpoint.traffic = {deployment_name: 100}
ml_client.online_endpoints.begin_create_or_update(endpoint).result()
print("Traffic directed to satellite-deploy")
