from __future__ import annotations

import csv
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
import urllib.parse

# Add parent directory of 'code' to sys.path so we can import 'code.main'
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

# Import main pipeline tools
try:
    from code.pipeline.ingestion import DatasetPaths, load_dataset, ClaimRecord
    from code.main import process_claim_row
except ImportError:
    # If root dir insert has different mapping
    sys.path.insert(0, str(ROOT_DIR / "code"))
    from pipeline.ingestion import DatasetPaths, load_dataset, ClaimRecord
    from main import process_claim_row

UI_DIR = Path(__file__).resolve().parent

def match_evidence_requirement(claim_object: str, claimed_part: str, claimed_issue: str, evidence_req_rows: list[dict[str, str]]) -> dict[str, str]:
    obj = claim_object.lower()
    issue = claimed_issue.lower()
    part = claimed_part.lower()

    target_req_id = None
    if obj == "car":
        if issue in ("dent", "scratch"):
            target_req_id = "REQ_CAR_BODY_PANEL"
        elif issue in ("crack", "glass_shatter", "broken_part", "missing_part"):
            target_req_id = "REQ_CAR_GLASS_LIGHT_MIRROR"
    elif obj == "laptop":
        if part in ("screen", "keyboard", "trackpad"):
            target_req_id = "REQ_LAPTOP_SCREEN_KEYBOARD_TRACKPAD"
        elif part in ("hinge", "lid", "corner", "body", "base", "port"):
            target_req_id = "REQ_LAPTOP_BODY_HINGE_PORT"
    elif obj == "package":
        if part in ("contents", "item"):
            target_req_id = "REQ_PACKAGE_CONTENTS"
        elif issue in ("water_damage", "stain"):
            target_req_id = "REQ_PACKAGE_LABEL_OR_STAIN"
        elif issue in ("crushed_packaging", "torn_packaging"):
            target_req_id = "REQ_PACKAGE_EXTERIOR"

    if not target_req_id:
        target_req_id = "REQ_GENERAL_OBJECT_PART"

    for row in evidence_req_rows:
        if row.get("requirement_id") == target_req_id:
            return row
            
    # Default fallback
    return {
        "requirement_id": "REQ_GENERAL_OBJECT_PART",
        "claim_object": "all",
        "applies_to": "general claim review",
        "minimum_image_evidence": "The claimed object and relevant part should be visible clearly enough to inspect the claimed condition."
    }

class ClaimsUIDashboardHandler(BaseHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(200)
        self.end_headers()

    def do_GET(self) -> None:
        url_parsed = urllib.parse.urlparse(self.path)
        path = url_parsed.path

        # Serve static assets
        if path == "/" or path == "/index.html":
            self.serve_file(UI_DIR / "index.html", "text/html")
        elif path == "/index.css":
            self.serve_file(UI_DIR / "index.css", "text/css")
        elif path == "/index.js":
            self.serve_file(UI_DIR / "index.js", "application/javascript")
        
        # Serve images from dataset directory
        elif path.startswith("/dataset/images/"):
            # Map request path to dataset file system
            rel_image_path = path.lstrip("/")
            full_image_path = ROOT_DIR / rel_image_path
            
            if full_image_path.is_file():
                ext = full_image_path.suffix.lower()
                content_type = "image/jpeg"
                if ext in (".png",):
                    content_type = "image/png"
                elif ext in (".gif",):
                    content_type = "image/gif"
                self.serve_file(full_image_path, content_type)
            else:
                self.send_error(404, f"Image not found: {rel_image_path}")

        # GET API: List all claims and predictions
        elif path == "/api/claims":
            query = urllib.parse.parse_qs(url_parsed.query)
            use_sample = query.get("sample", ["false"])[0].lower() == "true"
            
            claims_file = "sample_claims.csv" if use_sample else "claims.csv"
            output_file = "output_sample.csv" if use_sample else "output.csv"
            
            try:
                claims = self.load_claims_and_predictions(claims_file, output_file)
                self.send_json_response(200, claims)
            except Exception as e:
                self.send_json_response(500, {"error": f"Failed to load claims: {str(e)}"})
        
        # GET API: Get detailed claim trace
        elif path == "/api/claim_detail":
            query = urllib.parse.parse_qs(url_parsed.query)
            row_idx = int(query.get("row_idx", [0])[0])
            use_sample = query.get("sample", ["false"])[0].lower() == "true"
            
            try:
                detail = self.get_claim_trace_data(row_idx, use_sample)
                self.send_json_response(200, detail)
            except Exception as e:
                self.send_json_response(500, {"error": f"Failed to load trace: {str(e)}"})
        
        else:
            self.send_error(404, "Page not found")

    def do_POST(self) -> None:
        url_parsed = urllib.parse.urlparse(self.path)
        path = url_parsed.path

        # POST API: Re-run prediction pipeline on a specific row
        if path == "/api/run":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)
            try:
                params = json.loads(post_data.decode("utf-8"))
                row_idx = int(params.get("row_idx"))
                use_sample = bool(params.get("sample", False))
                
                # Force run pipeline to update cache and return trace
                result = self.get_claim_trace_data(row_idx, use_sample, force_run=True)
                
                # Write back to prediction CSV to keep it updated
                self.update_prediction_csv(row_idx, use_sample, result["decision"])
                
                self.send_json_response(200, result)
            except Exception as e:
                self.send_json_response(500, {"error": f"Error running pipeline: {str(e)}"})

        # POST API: Ask about this claim chat
        elif path == "/api/chat":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)
            try:
                params = json.loads(post_data.decode("utf-8"))
                row_idx = int(params.get("row_idx"))
                use_sample = bool(params.get("sample", False))
                question = str(params.get("question"))
                history = list(params.get("history", []))
                
                # Fetch detailed trace context
                trace = self.get_claim_trace_data(row_idx, use_sample)
                
                # Call cheap text LLM to answer the question grounded in the trace
                answer = self.answer_claim_question(trace, question, history)
                self.send_json_response(200, {"answer": answer})
            except Exception as e:
                self.send_json_response(500, {"error": f"Error answering question: {str(e)}"})
        else:
            self.send_error(404, "Endpoint not found")

    def serve_file(self, file_path: Path, content_type: str) -> None:
        if not file_path.is_file():
            self.send_error(404, f"File not found: {file_path.name}")
            return
        
        try:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(file_path.stat().st_size))
            self.end_headers()
            with file_path.open("rb") as f:
                self.wfile.write(f.read())
        except Exception as e:
            self.send_error(500, f"Error reading file: {str(e)}")

    def send_json_response(self, status: int, data: Any) -> None:
        try:
            response_bytes = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response_bytes)))
            self.end_headers()
            self.wfile.write(response_bytes)
        except Exception as e:
            self.send_error(500, f"JSON encoding error: {str(e)}")

    def load_claims_and_predictions(self, claims_filename: str, output_filename: str) -> list[dict[str, Any]]:
        dataset_dir = ROOT_DIR / "dataset"
        claims_csv = dataset_dir / claims_filename
        output_csv = ROOT_DIR / output_filename
        
        if not claims_csv.is_file():
            raise FileNotFoundError(f"Claims CSV not found: {claims_csv}")

        # Load claims
        claims_rows = []
        with claims_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                claims_rows.append({
                    "row_idx": idx,
                    "user_id": row.get("user_id"),
                    "image_paths": row.get("image_paths", ""),
                    "user_claim": row.get("user_claim", ""),
                    "claim_object": row.get("claim_object", "")
                })

        # Load output predictions
        predictions = {}
        if output_csv.is_file():
            with output_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    predictions[idx] = row

        # Merge them
        merged = []
        for idx, row in enumerate(claims_rows):
            pred = predictions.get(idx, {})
            row["prediction"] = pred
            merged.append(row)
            
        return merged

    def get_claim_trace_data(self, row_idx: int, use_sample: bool, force_run: bool = False) -> dict[str, Any]:
        dataset_dir = ROOT_DIR / "dataset"
        claims_file = "sample_claims.csv" if use_sample else "claims.csv"
        
        paths = DatasetPaths.from_dataset_dir(dataset_dir, claims_filename=claims_file)
        dataset = load_dataset(paths)
        
        if row_idx < 0 or row_idx >= len(dataset.claims):
            raise ValueError(f"Invalid row index: {row_idx}")
            
        claim = dataset.claims[row_idx]
        
        # Load pipeline imports
        from pipeline.claim_understanding import understand_claim
        from pipeline.image_analysis import check_image_quality, inspect_image_vlm
        from pipeline.fusion import fuse_evidence_and_risks
        from pipeline.decision import make_decision
        
        # Layer 2: Claim understanding
        understanding = understand_claim(claim)
        
        # Layer 3 & 4: Image quality check and VLM inspection
        image_findings = []
        pre_checks = []
        for image_ref in claim.images:
            pre_check = check_image_quality(image_ref.resolved_path)
            pre_checks.append(pre_check)
            finding = inspect_image_vlm(image_ref, claim.data.get("claim_object", "unknown"), pre_check)
            image_findings.append(finding)
            
        # Escalation routing check
        escalate = False
        escalation_reason = ""
        
        # Escalation condition 1: confidence is low on damage (between 0.1 and 0.6)
        low_confidence_damage = any(
            0.0 < f.get("issue_confidence", 0.0) < 0.6 and f.get("issue_type", "none") != "none"
            for f in image_findings
        )
        if low_confidence_damage:
            escalate = True
            escalation_reason = "Low VLM confidence on damage"
            
        # Escalation condition 2: Part conflicts
        claimed_part = understanding.claimed_object_part
        claimed_issue = understanding.claimed_issue_type
        conflict_detected = False
        if claimed_part != "unknown":
            visible_count = 0
            for f in image_findings:
                if claimed_part in f.get("visible_parts", []):
                    visible_count += 1
                    if claimed_issue != "unknown" and claimed_issue != "none":
                        if f.get("issue_type") in ("none", "unknown") and 0.4 <= f.get("issue_confidence", 0.0) < 0.7:
                            conflict_detected = True
        if conflict_detected:
            escalate = True
            escalation_reason = f"Discrepancy: {claimed_part} visible but damage details are uncertain"
            
        # Escalation condition 3: Multiple images disagree
        disagreement = False
        if len(image_findings) > 1 and claimed_part != "unknown":
            statuses = []
            for f in image_findings:
                if claimed_part in f.get("visible_parts", []):
                    statuses.append(f.get("issue_type"))
            if len(set(statuses)) > 1:
                disagreement = True
        if disagreement:
            escalate = True
            escalation_reason = f"Conflicting findings across images for {claimed_part}"

        # Re-run visual inspection with Gemini 1.5 Pro if escalated
        if escalate:
            escalated_findings = []
            for image_ref in claim.images:
                pre_check = check_image_quality(image_ref.resolved_path)
                finding = inspect_image_vlm(image_ref, claim.data.get("claim_object", "unknown"), pre_check, model_tier="strong")
                escalated_findings.append(finding)
            image_findings = escalated_findings

        # Layer 5: Evidence & risk fusion
        fusion = fuse_evidence_and_risks(
            claim,
            understanding,
            image_findings,
            list(dataset.user_history),
            list(dataset.evidence_requirements),
            disable_requirements=False
        )
        
        # Match literal requirement rule
        matched_rule = match_evidence_requirement(
            claim.data.get("claim_object", "unknown"),
            understanding.claimed_object_part,
            understanding.claimed_issue_type,
            list(dataset.evidence_requirements)
        )
        
        # Layer 6: Decision
        decision = make_decision(claim, understanding, image_findings, fusion)
        
        # User history risk details
        user_history = {}
        for row in dataset.user_history:
            if row.get("user_id") == claim.user_id:
                user_history = row
                break
                
        past_claims = int(user_history.get("past_claim_count") or 0)
        accept_claims = int(user_history.get("accept_claim") or 0)
        manual_review_claims = int(user_history.get("manual_review_claim") or 0)
        rejected_claims = int(user_history.get("rejected_claim") or 0)
        last_90_days = int(user_history.get("last_90_days_claim_count") or 0)
        risk_score = fusion["risk_score"]

        # Map details for risk flags sources
        risk_flags_detail = []
        flags_list = fusion["risk_flags"].split(";")
        for flag in flags_list:
            if flag == "none":
                continue
            elif flag == "blurry_image":
                risk_flags_detail.append({"flag": flag, "source": "OpenCV Laplacian blur check (<15.0 variance)"})
            elif flag == "unreadable_image":
                risk_flags_detail.append({"flag": flag, "source": "Failed to decode/load image file"})
            elif flag == "cropped_or_obstructed":
                risk_flags_detail.append({"flag": flag, "source": "VLM quality pre-check"})
            elif flag == "low_light_or_glare":
                risk_flags_detail.append({"flag": flag, "source": "VLM quality pre-check"})
            elif flag == "wrong_angle":
                risk_flags_detail.append({"flag": flag, "source": "VLM quality pre-check"})
            elif flag == "wrong_object":
                risk_flags_detail.append({"flag": flag, "source": "Object class check (does not match claim)"})
            elif flag == "wrong_object_part":
                risk_flags_detail.append({"flag": flag, "source": "Object part mismatch (claimed part not visible)"})
            elif flag == "claim_mismatch":
                risk_flags_detail.append({"flag": flag, "source": "Visual mismatch with claim transcript details"})
            elif flag == "user_history_risk":
                risk_flags_detail.append({"flag": flag, "source": f"User claim history (past: {past_claims}, rejected: {rejected_claims})"})
            elif flag == "possible_manipulation":
                risk_flags_detail.append({"flag": flag, "source": "VLM Authenticity analysis"})
            elif flag == "non_original_image":
                risk_flags_detail.append({"flag": flag, "source": "VLM Source screening"})
            elif flag == "text_instruction_present":
                risk_flags_detail.append({"flag": flag, "source": "OCR Adversarial instruction screening"})
            elif flag == "manual_review_required":
                risk_flags_detail.append({"flag": flag, "source": f"Risk threshold exceeded (score: {risk_score}) or authenticity flags"})
            else:
                risk_flags_detail.append({"flag": flag, "source": "Pipeline safety policy check"})

        # Map decisions values to lowercase string values for frontend compatibility
        evidence_met_str = "true" if decision["evidence_standard_met"] else "false"
        valid_image_str = "true" if decision["valid_image"] else "false"

        decision_payload = {
            "evidence_standard_met": evidence_met_str,
            "evidence_standard_met_reason": decision["evidence_standard_met_reason"],
            "risk_flags": decision["risk_flags"],
            "issue_type": decision["issue_type"],
            "object_part": decision["object_part"],
            "claim_status": decision["claim_status"],
            "claim_status_justification": decision["claim_status_justification"],
            "supporting_image_ids": decision["supporting_image_ids"],
            "valid_image": valid_image_str,
            "severity": decision["severity"]
        }

        # Format image checks mapping
        quality_checks_ui = []
        for index, item in enumerate(pre_checks):
            quality_checks_ui.append({
                "image_id": claim.images[index].image_id,
                "valid_image": item["valid_image"],
                "quality_flags": item["quality_flags"],
                "reason": item["reason"],
                "resolution": item["resolution"],
                "laplacian_var": item["laplacian_var"]
            })

        return {
            "row_idx": row_idx,
            "user_id": claim.user_id,
            "claim_object": claim.data.get("claim_object", "unknown"),
            "image_paths": claim.data.get("image_paths", ""),
            "user_claim": claim.data.get("user_claim", ""),
            
            "model_info": {
                "name": "Gemini 1.5 Pro" if escalate else "Gemini 2.5 Flash",
                "escalated": escalate,
                "reason": escalation_reason
            },
            
            "understanding": {
                "claimed_object_part": understanding.claimed_object_part,
                "claimed_issue_type": understanding.claimed_issue_type,
                "claim_clarity": understanding.claim_clarity
            },
            
            "image_quality_checks": quality_checks_ui,
            "image_findings": image_findings,
            
            "matched_rule": matched_rule,
            
            "fusion": {
                "evidence_standard_met": evidence_met_str,
                "evidence_standard_met_reason": decision["evidence_standard_met_reason"],
                "risk_score": risk_score,
                "risk_flags": decision["risk_flags"],
                "risk_flags_detail": risk_flags_detail,
                "past_claim_count": past_claims,
                "accept_claim": accept_claims,
                "manual_review_claim": manual_review_claims,
                "rejected_claim": rejected_claims,
                "last_90_days_claim_count": last_90_days,
                "history_flags": user_history.get("history_flags", "none")
            },
            
            "decision": decision_payload
        }

    def answer_claim_question(self, trace: dict[str, Any], question: str, history: list[dict[str, str]]) -> str:
        from pipeline.llm_provider import call_text_llm
        
        # Build clean compact JSON context
        images_context = []
        for index, finding in enumerate(trace["image_findings"]):
            qc = trace["image_quality_checks"][index]
            images_context.append({
                "image_id": qc["image_id"],
                "image_quality_flags": qc["quality_flags"],
                "depicted_object": finding.get("depicted_object"),
                "visible_parts": finding.get("visible_parts"),
                "issue_type": finding.get("issue_type"),
                "issue_part": finding.get("issue_part"),
                "issue_confidence": finding.get("issue_confidence"),
                "authenticity_flags": finding.get("authenticity_flags")
            })
            
        context_obj = {
            "user_claim": trace["user_claim"],
            "layer2_claim_understanding": trace["understanding"],
            "layer3_4_images_audit": images_context,
            "layer5_fusion": {
                "matched_rule": trace["matched_rule"],
                "evidence_standard_met": trace["fusion"]["evidence_standard_met"],
                "risk_score": trace["fusion"]["risk_score"],
                "risk_flags": trace["fusion"]["risk_flags"]
            },
            "layer6_decision": trace["decision"],
            "model_info": trace["model_info"]
        }
        
        system_instruction = (
            "You are ClaimAssistant, an AI narrator explaining an already-finalized claim review decision to an insurance auditor or judge.\n"
            "Only use the provided JSON context. Do not change, contradict, or re-derive the claim_status, severity, or risk_flags.\n"
            "If asked to reconsider or if the user suggests a different status, hold the line: explain that the decision is final and grounded in the evidence, and restate the relevant evidence instead.\n"
            "If the question is unrelated to the current claim (e.g., asking about other users/claims or off-topic questions), state politely that you can only explain the selected claim and suggest selecting the appropriate claim in the sidebar.\n"
            "Keep your responses short (2-4 sentences) and always reference specific image IDs or details (like blur index, risk flags, or rules) when relevant."
        )
        
        # Format history
        history_str = ""
        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            history_str += f"{role.capitalize()}: {content}\n"
            
        prompt = f"""Finalized Claim Audit JSON Context:
{json.dumps(context_obj, indent=2)}

Conversation History:
{history_str}
Auditor's Question: "{question}"

Answer the Auditor's question in 2-4 sentences using only the context facts above. Ground your answer in specific image IDs (e.g., img_1) or rules when applicable:"""

        try:
            response_text = call_text_llm(
                prompt=prompt,
                system_instruction=system_instruction,
                model_tier="cheap"
            )
            return response_text.strip()
        except Exception as e:
            return f"Error generating answer: {str(e)}"

    def update_prediction_csv(self, row_idx: int, use_sample: bool, result_payload: dict[str, Any]) -> None:
        output_filename = "output_sample.csv" if use_sample else "output.csv"
        output_csv = ROOT_DIR / output_filename
        if not output_csv.is_file():
            return
            
        rows = []
        headers = []
        with output_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            headers = next(reader)
            rows = list(reader)
            
        if row_idx < len(rows):
            # Load claims to get static inputs
            dataset_dir = ROOT_DIR / "dataset"
            claims_file = "sample_claims.csv" if use_sample else "claims.csv"
            paths = DatasetPaths.from_dataset_dir(dataset_dir, claims_filename=claims_file)
            dataset = load_dataset(paths)
            claim = dataset.claims[row_idx]
            
            full_row = {
                "user_id": claim.user_id,
                "image_paths": claim.data.get("image_paths", ""),
                "user_claim": claim.data.get("user_claim", ""),
                "claim_object": claim.data.get("claim_object", ""),
                "evidence_standard_met": result_payload["evidence_standard_met"],
                "evidence_standard_met_reason": result_payload["evidence_standard_met_reason"],
                "risk_flags": result_payload["risk_flags"],
                "issue_type": result_payload["issue_type"],
                "object_part": result_payload["object_part"],
                "claim_status": result_payload["claim_status"],
                "claim_status_justification": result_payload["claim_status_justification"],
                "supporting_image_ids": result_payload["supporting_image_ids"],
                "valid_image": result_payload["valid_image"],
                "severity": result_payload["severity"]
            }
            
            new_row_values = [full_row.get(h, "") for h in headers]
            rows[row_idx] = new_row_values
            
            with output_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                writer.writerows(rows)
                
            from pipeline.llm_provider import save_caches
            save_caches()

def run_server(port: int = 8080) -> None:
    server_address = ("", port)
    httpd = HTTPServer(server_address, ClaimsUIDashboardHandler)
    print(f"\n====================================================")
    print(f" Claims Evidence Review Dashboard running at:")
    print(f" http://localhost:{port}")
    print(f"====================================================\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard server...")
        httpd.server_close()

if __name__ == "__main__":
    port = 8080
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    run_server(port)
