# HackerRank Orchestrate: Claims Multi-Modal Evidence Review System

This directory contains the production-quality, layered claim verification system developed for the HackerRank Orchestrate hackathon.

---

## 1. System Architecture

The core design principle is a **layered pipeline** with **deterministic final decision logic**. Instead of passing raw user claims and images to a single LLM call—which cannot guarantee consistency or enforce strict rules—this system breaks the process into distinct, testable modules:

```mermaid
graph TD
    A[dataset/claims.csv] --> B[Layer 1: Ingestion]
    B --> C[Layer 2: Claim Understanding]
    B --> D[Layer 3: Classical Quality Pre-check]
    D --> E[Layer 4: Multimodal VLM Inspection]
    C --> F[Layer 5: Evidence & Risk Fusion]
    E --> F
    F --> G[Layer 6: Deterministic Decision Logic]
    G --> H[output.csv]
```

### Layer Details:
1. **Layer 1: Ingestion (`code/pipeline/ingestion.py`)**
   - Parses the input CSV, resolves image paths, extracts image IDs, and handles missing/invalid files without crashing.
2. **Layer 2: Claim Understanding (`code/pipeline/claim_understanding.py`)**
   - Uses a structured LLM call (Gemini 2.5 Flash) to parse the user's chat transcript and extract the claim object, claimed issue, and object part. Focuses solely on text semantics.
3. **Layer 3: Quality Pre-check (`code/pipeline/image_analysis.py`)**
   - Uses OpenCV for image validation. Checks resolution, file size, corruption, and runs a classical Laplacian variance heuristic for blur detection. If an image fails, VLM analysis is bypassed to save cost.
4. **Layer 4: Visual VLM Inspection (`code/pipeline/image_analysis.py`)**
   - Queries a multimodal VLM (Gemini 2.5 Flash) with structured JSON schemas to identify visible parts, issue types, image quality flags (glare, wrong angle, etc.), and checks for text instructions (prompt injections) within the image.
5. **Layer 5: Evidence & Risk Fusion (`code/pipeline/fusion.py`)**
   - Integrates user claim history, VLM visual findings, and minimum requirements from `evidence_requirements.csv`. Detects mismatches (e.g. car color mismatch, incorrect model part) and flags anomalies.
6. **Layer 6: Decision (`code/pipeline/decision.py`)**
   - Determines `claim_status` (`supported`, `contradicted`, `not_enough_information`), output fields, and generates concise justifications grounded in the image evidence via an LLM.

---

## 2. Setup & Configuration

### Prerequisites
- Python 3.9+
- Installed packages (see root dependencies: OpenCV, HTTPX, python-dotenv)

### Environment Variables
Configure your credentials in a `.env` file in the repository root:
```env
# OpenRouter API Key (Recommended)
OPENROUTER_KEY=your_openrouter_api_key_here

# Alternatively, direct Google Gemini API Key
GEMINI_API_KEY=your_gemini_api_key_here
```

---

## 3. Running the System

### Core Prediction Pipeline
To run the claim verification system on the test set:
```bash
python code/main.py --claims-file claims.csv --output output.csv
```
Options:
- `--dataset <path>`: Path to the dataset directory (default: `dataset`).
- `--claims-file <filename>`: The filename inside the dataset directory (default: `claims.csv`).
- `--output <path>`: Output CSV file path (default: `output.csv`).
- `--no-escalation`: Disable model escalation and use only the cheaper model tier.

### Validation Script
To assert schema compliance, column ordering, and semantic constraints of any output CSV:
```bash
python code/evaluation/validate_output.py <path_to_csv> [expected_row_count]
```
For example:
```bash
python code/evaluation/validate_output.py output.csv 45
```

---

## 4. Evaluation & Ablation Workflow

The evaluation package runs the full pipeline alongside two ablations to measure design impact:
- **Run A (Full Pipeline)**: Standard run with requirements checking and escalation.
- **Run B (No Requirements)**: Bypasses minimum image requirements check to assess the role of deterministic constraints.
- **Run C (No Escalation)**: Bypasses routing edge cases to Gemini Pro, relying only on Gemini Flash.

To run the evaluation suite:
```bash
python code/evaluation/main.py
```
This writes predictions (`output_A.csv`, `output_B.csv`, `output_C.csv`) and compiles a comparative performance report to [evaluation_report.md](file:///d:/New%20folder/code/evaluation/evaluation_report.md).

---

## 5. Performance & Operational Guardrails

- **API Caching**: LLM and VLM outputs are cached locally inside `.cache/` (using SHA-256 hashes of inputs/images) to avoid duplicate model calls, reduce development latency, and keep costs minimal.
- **Rate-Limiting (RPM/TPM)**: Built-in exponential backoff in `llm_provider.py` handles throttling and retries automatically on 429 status codes.
- **Model Escalation**: Low-confidence predictions, conflicting visual findings, or mismatching images are automatically routed to the stronger `google/gemini-1.5-pro` model, ensuring high-quality reasoning where it counts.
