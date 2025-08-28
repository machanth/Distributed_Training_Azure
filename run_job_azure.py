import time
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient, command, Input, Output
from azure.ai.ml.entities import JobResourceConfiguration, Model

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

test_compute = os.getenv("TEST_COMPUTE_NAME")
test_vm_size = os.getenv("TEST_VM_SIZE")
test_min_nodes = int(os.getenv("TEST_MIN_NODES", 0))
test_max_nodes = int(os.getenv("TEST_MAX_NODES", 1))

model_name = os.getenv("MODEL_NAME")
endpoint_name = os.getenv("ENDPOINT_NAME")
deployment_name = os.getenv("DEPLOYMENT_NAME")
model_file = os.getenv("MODEL_FILE")

ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id,
    resource_group,
    workspace,
)

job = command(
    code=".",
    command="python train_ddp.py --data_dir ${{inputs.data}} --output_dir ${{outputs.model_dir}}",
    inputs={
        "data": Input(
            type="uri_folder",
            path="azureml://datastores/workspaceblobstore/paths/data/",
            mode="ro_mount",
        )
    },
    outputs={
        "model_dir": Output(type="uri_folder", mode="rw_mount")
    },
    environment="azureml:AzureML-ACPT-pytorch-1.13-py38-cuda11.7-gpu:1",
    compute=train_compute,
    distribution={
        "type": "pytorch",
        "process_count_per_instance": 1,
    },
    resources=JobResourceConfiguration(instance_count=2),
    experiment_name="satellite_ddp_experiment",
    display_name=model_name,
    environment_variables={
        "MODEL_FILE": os.getenv("MODEL_FILE", "satellite_cnn_ddp.pth")
    }
)

returned_job = ml_client.jobs.create_or_update(job)
print(f"Submitted job: {returned_job.name}")
print(f"Monitor in Studio: {returned_job.studio_url}")

while True:
    current_job = ml_client.jobs.get(returned_job.name)
    status = current_job.status
    print(f"[Job Status] {status}")
    if status in ["Completed", "Failed", "Canceled"]:
        break
    time.sleep(30)  

if status == "Completed":
    model = Model(
        path=f"azureml://jobs/{returned_job.name}/outputs/model_dir",
        name=model_name,
        type="custom_model",
    )
    ml_client.models.create_or_update(model)
    print("Model registered successfully as 'satellite_cnn'")
else:
    print(f"Job ended with status: {status}, skipping model registration.")
