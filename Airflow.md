Apache Airflow is workflow orchestration tool.

### Install Docker

Run on the Airflow server:
```
sudo apt update
sudo apt upgrade -y

sudo apt install -y \
    docker.io \
    docker-compose-v2 \
    git \
    curl \
    python3 \
    python3-pip

sudo systemctl enable docker
sudo systemctl start docker
```

### Verify:
```
docker --version
docker compose version
```

### Download the official Airflow Docker Compose configuration

Create an installation directory:
```
sudo mkdir -p /opt/airflow
sudo chown $USER:$USER /opt/airflow

cd /opt/airflow
```

Download the official Docker Compose file:
```
curl -LfO https://airflow.apache.org/docs/apache-airflow/3.4.0/docker-compose.yaml
```

### This configuration creates the following services:
- Container	Purpose
- airflow-apiserver	Airflow web interface and API
- airflow-scheduler	Schedules workflows
- airflow-dag-processor	Processes DAG files
- airflow-worker	Executes tasks
- airflow-triggerer	Handles asynchronous tasks
- postgres	Stores Airflow metadata
- redis	Message broker


The official configuration uses CeleryExecutor. 

### Create Airflow directories
```
mkdir -p dags logs plugins config

echo "AIRFLOW_UID=$(id -u)" > .env
```
Your directory structure:
```
/opt/airflow/
    |
    |--- docker-compose.yaml
    |--- .env
    |
    |--- dags/
    |--- logs/
    |--- plugins/
    |--- config/
```

Initialize Airflow
Run:
```
docker compose up airflow-init
```
Wait until initialization finishes successfully.

Then start Airflow:
```
docker compose up -d
```
Check containers:
```
docker ps
```

Check logs:
```
docker compose logs -f airflow-apiserver
```
### Access Airflow Web UI

Open your browser:
```
http://AIRFLOW_SERVER_IP:8080
```
The official quick-start configuration creates these default credentials:
```
Username: airflow
Password: airflow
```
<img width="1882" height="1042" alt="image" src="https://github.com/user-attachments/assets/108b3bc4-8676-4b9b-9467-a75c9e0acc5d" />

### Difference between AirFlow and MLFlow:
The easiest way to understand:

- Airflow = Manages and orchestrates workflows.
- MLflow = Manages machine learning experiments and models.

| Feature | Apache Airflow | MLflow |
|---|---|---|
| Primary purpose | Workflow orchestration | ML lifecycle management |
| Workflow scheduling | Yes | No |
| DAG management | Yes | No |
| Task dependencies | Yes | No |
| Model training | Can trigger training jobs | Tracks training experiments |
| Experiment tracking | No, not natively | Yes |
| Model versioning | No | Yes |
| Model registry | No | Yes |
| Parameter tracking | No, not natively | Yes |
| Model deployment | Can orchestrate deployment | Supports model deployment workflows |

### Architecture
```
             USER
               |
               v
          AIRFLOW UI
               |
               v
        AIRFLOW SCHEDULER
               |
       +-------+-------+
       |               |
       v               v
  DATA PREP       DATA ANALYSIS
       |               |
       v               v
  PREPROCESSING   FEATURE ENGINEERING
       |               |
       +-------+-------+
               |
               v
          MODEL TRAINING
               |
               v
             MLFLOW
               |
       +-------+-------+
       |       |       |
       v       v       v
   Parameters Metrics Artifacts
               |
               v
         MODEL REGISTRY
               |
               v
         MODEL DEPLOYMENT
```
