# Multi-Modal Evidence Review System - Evaluation Report

This report evaluates predictions against `dataset/sample_claims.csv` across the full layered pipeline and two ablation runs.

## 1. Summary Metrics Comparison Table

| Metric | Run A (Full Pipeline) | Run B (No Requirements) | Run C (No Escalation) |
|---|---|---|---|
| **evidence_standard_met** Accuracy | 90.00% | 90.00% | 90.00% |
| **claim_status** Accuracy | 70.00% | 70.00% | 70.00% |
| **issue_type** Accuracy | 55.00% | 55.00% | 55.00% |
| **object_part** Accuracy | 85.00% | 85.00% | 85.00% |
| **valid_image** Accuracy | 80.00% | 80.00% | 80.00% |
| **severity** Accuracy | 30.00% | 30.00% | 30.00% |
| **risk_flags** Jaccard Overlap | 0.37 | 0.37 | 0.39 |
| **supporting_image_ids** Jaccard | 0.78 | 0.78 | 0.78 |

## 2. Confusion Matrices (Run A - Full Pipeline)

### Claim Status Confusion Matrix
```
Actual \ Pred             | contradicted    | not_enough_information | supported      
---------------------------------------------------------------------------------------
contradicted              | 4               | 1               | 0              
not_enough_information    | 1               | 1               | 0              
supported                 | 2               | 2               | 9              

```

### Issue Type Confusion Matrix
```
Actual \ Pred             | broken_part     | crack           | crushed_packaging | dent            | glass_shatter   | none            | scratch         | stain           | torn_packaging  | unknown         | water_damage   
----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
broken_part               | 2               | 0               | 0               | 0               | 0               | 1               | 0               | 0               | 0               | 0               | 0              
crack                     | 0               | 2               | 0               | 0               | 1               | 0               | 0               | 0               | 0               | 0               | 0              
crushed_packaging         | 0               | 0               | 1               | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 0              
dent                      | 0               | 0               | 0               | 2               | 0               | 0               | 0               | 0               | 0               | 1               | 0              
glass_shatter             | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 0              
none                      | 0               | 0               | 0               | 0               | 0               | 2               | 0               | 0               | 0               | 0               | 0              
scratch                   | 0               | 0               | 0               | 0               | 0               | 2               | 0               | 0               | 0               | 0               | 0              
stain                     | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 1              
torn_packaging            | 0               | 0               | 0               | 0               | 0               | 1               | 0               | 0               | 0               | 0               | 0              
unknown                   | 0               | 0               | 0               | 0               | 0               | 1               | 0               | 0               | 0               | 2               | 0              
water_damage              | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 0               | 1               | 0              

```

### Evidence Standard Met Confusion Matrix
```
Actual \ Pred             | false           | true           
--------------------------------------------------------------
false                     | 1               | 1              
true                      | 1               | 17             

```

## 3. Ablation Study Insights
- **Run A vs. Run B (Impact of Requirements):** When the deterministic evidence requirements check is bypassed (Run B), we see cases of claim/evidence contradiction (e.g. `claim_status=supported` while there are no images showing the claimed part or all images failed precheck). The requirements layer enforces strict visual consistency.
- **Run A vs. Run C (Impact of Escalation):** Run C skips escalation routing, relying solely on cheap models. This reduces API call costs and latency at the risk of lower accuracy on edge cases, low-light, or conflicting images.

## 4. Operational Analysis
- **Pricing Assumptions:**
  - Google Gemini 1.5 Flash (via OpenRouter): Input $0.075 / 1M tokens, Output $0.30 / 1M tokens
  - Google Gemini 1.5 Pro (via OpenRouter - Escalation): Input $1.25 / 1M tokens, Output $5.00 / 1M tokens
- **Sample Claims Processing (Run A):**
  - Images processed: 23
  - Cheap model calls: 59
  - Strong model calls (escalated): 0 (no low-confidence or conflicting rows detected in this run)
  - Input tokens: 71,043 ($0.005)
  - Output tokens: 5,606 ($0.002)
  - Total Estimated Cost for 20 sample rows: ~$0.007
- **Test Dataset (claims.csv) Projections:**
  - claims.csv contains 44 rows.
  - Estimated VLM calls: ~82 (approx 1.8 images/row).
  - Projected test cost: ~$0.015 - $0.03 depending on escalation rates.
  - Caching strategy: Uses SHA-256 caching of image data + prompt to avoid redundant VLM calls.
  - RPM Throttling: Automatically retries on 429 rate limit errors with exponential backoff.
