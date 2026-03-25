# Replication Package for "SILENT: Predicting Self-Admitted Technical Debt Without Comments Using Source Code Semantics"

This repository provides the replication package for our study, enabling researchers to reproduce our analysis of identifying Self-Admitted Technical Debt (SATD) directly from source code when comments are unavailable.

## Repository Structure

The repository is structured as follows:

*   **`dataset/`**
    *   Contains the method-level Java datasets used in the study. Before running the experiments, please unzip the dataset files in this directory.
*   **`src/`**
    *   Includes core implementation scripts for model training and evaluation (CodeBERT, Llama, GPT, and Random Forest).
*   **`analysis/`**
    *   Includes scripts to perform post-experiment analysis and generate visualizations used in the paper.
*   **`results/`**
    *   Contains experimental results, logs, and generated visualizations.

## Requirements

You can execute the replication package using Docker or by setting up a local Python environment.

### Docker Environment (Recommended)

*   **Docker** version 27.3 or later
*   **Docker Compose** version 2.30 or later
*   **NVIDIA Container Toolkit** (for GPU acceleration)

### Local Environment

*   **Python** 3.12 or later
*   Required Python libraries are listed in `requirements.txt`.

## Setup and Execution

### Using Docker

1.  **Build and Run Docker Container**:
    ```bash
    docker compose up --build -d
    ```

2.  **Execute Experiments**:
    Access the running container and execute the scripts:
    ```bash
    docker compose exec satd-model bash
    # Inside the container, run any of the scripts below
    python3 src/run_codebert.py  
    ```

### Execution

#### 1. CodeBERT
To run the CodeBERT model:

```bash
python3 src/run_codebert.py
```

By default, the script runs with `--input_mode code`. You can specify a different input mode using the `--input_mode` argument:

*   **`--input_mode code`**: Uses only the source code for prediction (CodeBERT only).
*   **`--input_mode metrics`**: Uses only the code metrics for prediction.
*   **`--input_mode all`**: Uses a combination of source code and code metrics for prediction.

#### 2. Random Forest
To run the Random Forest model using code metrics:
```bash
python3 src/run_random_forest.py --sampling_strategy smote
```

#### 3. GPT
To run the GPT model (requires an OpenAI API Key):
```bash
export OPENAI_API_KEY='your-api-key'
python3 src/run_gpt.py --model gpt-5.1 
```

#### 4. Code Llama
To run the Code Llama model:
```bash
python3 src/run_llama.py
```

## Analysis and Visualization

After running the experiments, you can generate the figures and analysis results used in the paper:

1.  **Generate Metric Analysis**:
    Produces boxplots for various code metrics.
    ```bash
    python3 analysis/create_metric_boxplots.py
    ```

2.  **Compare Model Predictions**:
    Generates a Venn diagram comparing predictions across different models.
    ```bash
    python3 analysis/create_venn_diagram.py
    ```

3.  **Extract Frequent SATD Keywords**:
    Extracts the most frequent words found in SATD methods.
    ```bash
    python3 analysis/extract_frequent_words.py
    ```

Results will be saved in the `results/metric_analysis/` directory.
