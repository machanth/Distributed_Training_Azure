from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient
from azure.ai.ml.entities import AmlCompute

# from dotenv import load_dotenv
import os

# load_dotenv()

subscription_id = os.getenv("SUBSCRIPTION_ID")
resource_group = os.getenv("RESOURCE_GROUP")
workspace = os.getenv("WORKSPACE_NAME")

train_compute = os.getenv("TRAIN_COMPUTE_NAME")
train_vm_size = os.getenv("TRAIN_VM_SIZE")
train_min_nodes = int(os.getenv("TRAIN_MIN_NODES", 0))
train_max_nodes = int(os.getenv("TRAIN_MAX_NODES", 2))

ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id,
    resource_group,
    workspace,
)
 
cpu_cluster = AmlCompute(
    name=train_compute,
    type="amlcompute",
    size=train_vm_size,
    min_instances=train_min_nodes,
    max_instances=train_max_nodes,
    idle_time_before_scale_down=120,
)
# update computer cluster
ml_client.compute.begin_create_or_update(cpu_cluster).result()
print(f"Compute cluster created/updated: {train_compute}")
