// --- State Management ---
let currentDataset = "test"; // "test" or "sample"
let claimsData = [];
let filteredClaims = [];
let activeClaimIndex = null;
let currentFilter = "all";

// Q&A Chat Session History
let assistantHistory = [];
let currentTraceData = null;

// --- DOM References ---
const datasetSelect = document.getElementById("dataset-select");
const searchInput = document.getElementById("search-input");
const filterTabs = document.querySelectorAll(".filter-tab");
const claimsList = document.getElementById("claims-list");
const claimsCount = document.getElementById("claims-count");

const welcomeScreen = document.getElementById("welcome-screen");
const claimDetails = document.getElementById("claim-details");

const claimObject = document.getElementById("claim-object");
const claimRowIndex = document.getElementById("claim-row-index");
const claimUserId = document.getElementById("claim-user-id");
const btnRerun = document.getElementById("btn-rerun");

const verdictBadge = document.getElementById("verdict-badge");
const verdictSeverity = document.getElementById("verdict-severity");
const verdictSupportingImages = document.getElementById("verdict-supporting-images");
const verdictJustification = document.getElementById("verdict-justification");
const verdictAnchorBox = document.getElementById("verdict-anchor-box");
const evidenceStandardBox = document.getElementById("evidence-standard-box");
const evidenceStandardStatus = document.getElementById("evidence-standard-status");
const evidenceStandardReason = document.getElementById("evidence-standard-reason");

// Literal rule elements
const matchedRuleId = document.getElementById("matched-rule-id");
const matchedRuleText = document.getElementById("matched-rule-text");

// Stepper trace elements
const stepIngestion = document.getElementById("step-ingestion");
const stepUnderstanding = document.getElementById("step-understanding");
const stepQuality = document.getElementById("step-quality");
const stepVision = document.getElementById("step-vision");
const stepFusion = document.getElementById("step-fusion");
const stepDecision = document.getElementById("step-decision");

const chatContainer = document.getElementById("chat-container");
const modelBadgeContainer = document.getElementById("model-badge-container");
const riskScoreVal = document.getElementById("risk-score-val");
const riskFlagsList = document.getElementById("risk-flags-list");
const imagesGrid = document.getElementById("images-grid");

// Communication tabs DOM (Added Feature)
const tabTranscript = document.getElementById("tab-transcript");
const tabAssistant = document.getElementById("tab-assistant");
const contentTranscript = document.getElementById("content-transcript");
const contentAssistant = document.getElementById("content-assistant");

const assistantForm = document.getElementById("assistant-form");
const assistantInput = document.getElementById("assistant-input");
const btnAssistantSend = document.getElementById("btn-assistant-send");
const assistantHistoryDiv = document.getElementById("assistant-history");
const suggestedChipsDiv = document.getElementById("suggested-chips");

// Lightbox modal references
const imageModal = document.getElementById("image-modal");
const modalImage = document.getElementById("modal-image");
const modalCaption = document.getElementById("modal-caption");
const modalClose = document.getElementById("modal-close");

// --- Initialization ---
document.addEventListener("DOMContentLoaded", () => {
  fetchClaims();

  // Event Listeners
  datasetSelect.addEventListener("change", (e) => {
    currentDataset = e.target.value;
    activeClaimIndex = null;
    welcomeScreen.style.display = "flex";
    claimDetails.style.display = "none";
    fetchClaims();
  });

  searchInput.addEventListener("input", filterClaimsList);

  filterTabs.forEach(tab => {
    tab.addEventListener("click", () => {
      filterTabs.forEach(t => t.classList.remove("active"));
      tab.classList.add("active");
      currentFilter = tab.getAttribute("data-filter");
      filterClaimsList();
    });
  });

  btnRerun.addEventListener("click", runPredictionPipeline);

  // Tab switching logic (Added Feature)
  tabTranscript.addEventListener("click", () => {
    tabTranscript.classList.add("active");
    tabAssistant.classList.remove("active");
    contentTranscript.style.display = "block";
    contentAssistant.style.display = "none";
  });

  tabAssistant.addEventListener("click", () => {
    tabAssistant.classList.add("active");
    tabTranscript.classList.remove("active");
    contentTranscript.style.display = "none";
    contentAssistant.style.display = "block";
    assistantHistoryDiv.scrollTop = assistantHistoryDiv.scrollHeight;
  });

  // Assistant Q&A Chat Form Submission (Added Feature)
  assistantForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitQuestion();
  });

  // Lightbox close handler
  modalClose.addEventListener("click", () => {
    imageModal.style.display = "none";
  });
  imageModal.addEventListener("click", (e) => {
    if (e.target === imageModal || e.target === modalClose) {
      imageModal.style.display = "none";
    }
  });
});

// --- Image URL resolver helper function ---
function resolveImageUrl(rawPath) {
  if (!rawPath) return "";
  // Check if it already starts with absolute path or dataset prefix
  if (rawPath.startsWith("/") || rawPath.startsWith("http") || rawPath.startsWith("data:")) {
    return rawPath;
  }
  // Normalize windows backslashes
  const cleanPath = rawPath.replace(/\\/g, "/");
  if (cleanPath.startsWith("dataset/")) {
    return `/${cleanPath}`;
  }
  return `/dataset/${cleanPath}`;
}

// --- API Calls ---
async function fetchClaims() {
  claimsCount.innerText = "Loading claims data...";
  claimsList.innerHTML = "";
  
  const isSample = currentDataset === "sample";
  try {
    const res = await fetch(`/api/claims?sample=${isSample}`);
    if (!res.ok) throw new Error("Server returned non-200");
    claimsData = await res.json();
    filterClaimsList();
  } catch (err) {
    claimsCount.innerText = "Error loading claims from API.";
    console.error(err);
  }
}

async function runPredictionPipeline() {
  if (activeClaimIndex === null) return;
  
  const originalHtml = btnRerun.innerHTML;
  btnRerun.disabled = true;
  btnRerun.innerHTML = `<span class="spinner"></span> Executing...`;

  const claim = claimsData[activeClaimIndex];
  const payload = {
    row_idx: claim.row_idx,
    sample: currentDataset === "sample"
  };

  try {
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    
    if (!res.ok) throw new Error("Execution failed");
    const updatedTrace = await res.json();
    
    claimsData[activeClaimIndex].prediction = updatedTrace.decision;
    renderClaimDetailsWithTrace(updatedTrace);
    renderClaimsList();
  } catch (err) {
    alert("Pipeline execution failed: " + err.message);
  } finally {
    btnRerun.disabled = false;
    btnRerun.innerHTML = originalHtml;
  }
}

async function fetchClaimTrace(rowIdx) {
  const isSample = currentDataset === "sample";
  try {
    const res = await fetch(`/api/claim_detail?row_idx=${rowIdx}&sample=${isSample}`);
    if (!res.ok) throw new Error("Failed to load details");
    const traceData = await res.json();
    renderClaimDetailsWithTrace(traceData);
  } catch (err) {
    console.error(err);
    alert("Error fetching detailed trace from backend: " + err.message);
  }
}

// Q&A Chat panel Question Submission (Added Feature)
async function submitQuestion(questionText = null) {
  const qText = (questionText || assistantInput.value).trim();
  if (!qText || activeClaimIndex === null) return;

  assistantInput.value = "";
  
  // Render user question bubble
  appendChatBubble("user", qText);
  assistantHistory.push({ role: "user", content: qText });

  // Render loading state bubble
  const loadingBubble = appendChatBubble("bot loading", `<span class="spinner"></span> Assistant is reading audit trail...`);

  // Disable inputs while generating
  assistantInput.disabled = true;
  btnAssistantSend.disabled = true;

  const payload = {
    row_idx: activeClaimIndex,
    sample: currentDataset === "sample",
    question: qText,
    history: assistantHistory.slice(0, -1) // Excluding the latest question
  };

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    
    if (!res.ok) throw new Error("Q&A Generation failed");
    const data = await res.json();
    
    // Remove loading bubble
    loadingBubble.remove();
    
    // Render assistant answer bubble
    appendChatBubble("bot", data.answer);
    assistantHistory.push({ role: "assistant", content: data.answer });
  } catch (err) {
    loadingBubble.remove();
    appendChatBubble("bot", `Failed to retrieve answer: ${err.message}. Grounded facts are locked. Please try again.`);
  } finally {
    assistantInput.disabled = false;
    btnAssistantSend.disabled = false;
    assistantInput.focus();
  }
}

function appendChatBubble(role, content) {
  const bubble = document.createElement("div");
  bubble.className = `assistant-bubble ${role}`;
  bubble.innerHTML = content;
  assistantHistoryDiv.appendChild(bubble);
  assistantHistoryDiv.scrollTop = assistantHistoryDiv.scrollHeight;
  return bubble;
}

// --- Sidebar list rendering ---
function filterClaimsList() {
  const searchTerm = searchInput.value.toLowerCase().trim();
  
  filteredClaims = claimsData.filter(claim => {
    const matchesSearch = 
      claim.user_id.toLowerCase().includes(searchTerm) ||
      claim.user_claim.toLowerCase().includes(searchTerm) ||
      claim.claim_object.toLowerCase().includes(searchTerm);
      
    if (!matchesSearch) return false;
    
    const status = (claim.prediction?.claim_status || "unprocessed").toLowerCase();
    if (currentFilter === "all") return true;
    if (currentFilter === "not_enough_information") {
      return status === "not_enough_information" || status === "unprocessed";
    }
    return status === currentFilter;
  });

  renderClaimsList();
}

function renderClaimsList() {
  claimsCount.innerText = `Registry: ${filteredClaims.length} Claims`;
  claimsList.innerHTML = "";

  if (filteredClaims.length === 0) {
    claimsList.innerHTML = `<li class="claims-count" style="padding: 1rem 1.25rem;">No matching claims found.</li>`;
    return;
  }

  filteredClaims.forEach(claim => {
    const li = document.createElement("li");
    li.className = `claim-item ${claim.row_idx === activeClaimIndex ? "active" : ""}`;
    
    const status = claim.prediction?.claim_status || "unprocessed";
    const statusLabel = status === "not_enough_information" ? "unclear" : status;
    const cleanStatusClass = `color-${status}`;
    
    const snippet = claim.user_claim.split(" | ")[0] || "";
    const cleanSnippet = snippet.replace(/^(customer|agent|support):\s*/i, "");

    li.innerHTML = `
      <div class="item-top">
        <span class="item-user">${claim.user_id}</span>
        <span class="item-status ${cleanStatusClass}">${statusLabel}</span>
      </div>
      <div class="item-desc">${cleanSnippet}</div>
      <div class="item-footer">
        <span>Row ${claim.row_idx + 2} • ${claim.claim_object.toUpperCase()}</span>
        <span>${(claim.image_paths.split(";").length)} image(s)</span>
      </div>
    `;

    li.addEventListener("click", () => {
      document.querySelectorAll(".claim-item").forEach(item => item.classList.remove("active"));
      li.classList.add("active");
      activeClaimIndex = claim.row_idx;
      fetchClaimTrace(claim.row_idx);
    });

    claimsList.appendChild(li);
  });
}

// --- Redesign - Detailed trace rendering ---
function renderClaimDetailsWithTrace(trace) {
  currentTraceData = trace;
  welcomeScreen.style.display = "none";
  claimDetails.style.display = "flex";

  // Reset tabs to default Claim Transcript
  tabTranscript.classList.add("active");
  tabAssistant.classList.remove("active");
  contentTranscript.style.display = "block";
  contentAssistant.style.display = "none";

  // Reset Assistant chat and chips (Added Feature)
  assistantHistory = [];
  assistantHistoryDiv.innerHTML = `
    <div class="assistant-bubble bot">
      Hello! I am the Claim Assistant narrator. I explain the finalized, computed review facts for this claim. Ask me anything!
    </div>
  `;
  renderSuggestedChips(trace);

  // Metadata Header
  claimObject.innerText = trace.claim_object;
  claimRowIndex.innerText = `Row ${trace.row_idx + 2}`;
  claimUserId.innerText = `User ID: ${trace.user_id}`;

  // Verdict Anchor
  const status = trace.decision.claim_status || "unprocessed";
  verdictBadge.innerText = status.replace(/_/g, " ");
  
  verdictSeverity.innerText = trace.decision.severity || "unknown";
  verdictSupportingImages.innerText = trace.decision.supporting_image_ids || "none";
  verdictJustification.innerText = trace.decision.claim_status_justification || "No justification available.";

  // Dynamic colors for verdict anchor box
  verdictAnchorBox.className = `verdict-anchor-box status-${status}`;
  verdictBadge.className = `verdict-title color-${status}`;

  // Evidence standard met card
  const stdMet = trace.decision.evidence_standard_met === "true";
  evidenceStandardStatus.innerText = stdMet ? "MET" : "NOT MET";
  evidenceStandardReason.innerText = trace.decision.evidence_standard_met_reason || "";
  evidenceStandardBox.className = "standard-status-box " + (stdMet ? "met" : "not-met");

  // Matched literal rule
  matchedRuleId.innerText = trace.matched_rule.requirement_id;
  matchedRuleText.innerText = trace.matched_rule.minimum_image_evidence;

  // Escalation Badge near the verdict
  modelBadgeContainer.innerHTML = "";
  const info = trace.model_info;
  const escBadge = document.createElement("span");
  escBadge.className = `model-badge ${info.escalated ? "escalated" : "standard"}`;
  
  if (info.escalated) {
    escBadge.innerHTML = `⚠️ ${info.name}`;
    const reasonSpan = document.createElement("span");
    reasonSpan.className = "model-reason";
    reasonSpan.innerText = `Escalated: ${info.reason}`;
    modelBadgeContainer.appendChild(escBadge);
    modelBadgeContainer.appendChild(reasonSpan);
  } else {
    escBadge.innerHTML = `🤖 ${info.name}`;
    modelBadgeContainer.appendChild(escBadge);
  }

  // --- STEP-BY-STEP PIPELINE AUDIT TRACE ---
  resetTraceStepper();

  // Step 1: Ingestion
  const imgPathsList = trace.image_paths.split(";");
  updateStep("ingestion", "success-state", 
    `Resolved ${imgPathsList.length} image path(s). Checked reference IDs: ${imgPathsList.map(p => p.split("/").pop().split(".")[0]).join(", ")}.`
  );

  // Step 2: Claim Understanding
  const und = trace.understanding;
  const undDetailsHtml = `
    <div class="step-details">
      <div class="detail-line"><span class="detail-lbl">Claimed Object:</span><span class="detail-val">${trace.claim_object.toUpperCase()}</span></div>
      <div class="detail-line"><span class="detail-lbl">Claimed Part:</span><span class="detail-val">${und.claimed_object_part}</span></div>
      <div class="detail-line"><span class="detail-lbl">Claimed Issue:</span><span class="detail-val">${und.claimed_issue_type}</span></div>
      <div class="detail-line"><span class="detail-lbl">Transcript Clarity:</span><span class="detail-val">${und.claim_clarity}</span></div>
    </div>
  `;
  const undStatusClass = (und.claimed_object_part === "unknown") ? "error-state" : "success-state";
  updateStep("understanding", undStatusClass, `Extracted claim details from transcript conversation.`, undDetailsHtml);

  // Step 3: Quality Checks
  const qcs = trace.image_quality_checks;
  const allPassed = qcs.every(q => q.valid_image);
  const qualityDetailsHtml = `
    <div class="step-details">
      ${qcs.map(q => `
        <div class="detail-line">
          <span class="detail-lbl">Image ${q.image_id}:</span>
          <span class="detail-val" style="color: ${q.valid_image ? "var(--success)" : "var(--danger)"}">
            ${q.valid_image ? "Pass" : "Flagged"} (${q.laplacian_var.toFixed(1)} Var, ${q.resolution[0]}x${q.resolution[1]})
          </span>
        </div>
      `).join("")}
    </div>
  `;
  updateStep("quality", allPassed ? "success-state" : "error-state", 
    allPassed ? "All images passed resolution & blur heuristics." : "One or more images failed quality pre-checks.", 
    qualityDetailsHtml
  );

  // Step 4: Vision Inspection
  const vlm = trace.image_findings;
  const visionDetailsHtml = `
    <div class="step-details">
      ${vlm.map((f, i) => {
        const imgId = qcs[i]?.image_id || i;
        return `
          <div style="margin-bottom: 0.5rem; border-bottom: 1px dashed var(--border-color); padding-bottom: 0.5rem;">
            <strong>Evidence ID: ${imgId}</strong>
            <div class="detail-line"><span class="detail-lbl">Depicted:</span><span class="detail-val">${f.depicted_object}</span></div>
            <div class="detail-line"><span class="detail-lbl">Visible Parts:</span><span class="detail-val">${f.visible_parts.join(", ") || "none"}</span></div>
            <div class="detail-line"><span class="detail-lbl">Detected Damage:</span><span class="detail-val">${f.issue_type} (on ${f.issue_part})</span></div>
            <div class="detail-line"><span class="detail-lbl">Confidence:</span><span class="detail-val">${(f.issue_confidence * 100).toFixed(0)}%</span></div>
            ${f.ocr_text_snippet ? `<div class="detail-line"><span class="detail-lbl">OCR text:</span><span class="detail-val">"${f.ocr_text_snippet}"</span></div>` : ""}
          </div>
        `;
      }).join("")}
    </div>
  `;
  updateStep("vision", "success-state", `Multimodal VLM analyzed visual features and screened for prompt manipulations.`, visionDetailsHtml);

  // Step 5: Fusion
  const fus = trace.fusion;
  const fusionDetailsHtml = `
    <div class="step-details">
      <div class="detail-line"><span class="detail-lbl">Matched Contract ID:</span><span class="detail-val">${trace.matched_rule.requirement_id}</span></div>
      <div class="detail-line"><span class="detail-lbl">Historical Risk Score:</span><span class="detail-val">${fus.risk_score}</span></div>
      <div class="detail-line"><span class="detail-lbl">Risk Flags:</span><span class="detail-val">${fus.risk_flags}</span></div>
    </div>
  `;
  updateStep("fusion", stdMet ? "success-state" : "error-state", 
    stdMet ? "Requirements successfully satisfied. Visual evidence is sufficient." : "Evidence requirements check failed.",
    fusionDetailsHtml
  );

  // Step 6: Decision
  const dec = trace.decision;
  const decisionDetailsHtml = `
    <div class="step-details">
      <div class="detail-line"><span class="detail-lbl">Final Verdict:</span><span class="detail-val" style="text-transform: uppercase; color: var(--accent);">${dec.claim_status}</span></div>
      <div class="detail-line"><span class="detail-lbl">Valid Image Set:</span><span class="detail-val">${dec.valid_image}</span></div>
      <div class="detail-line"><span class="detail-lbl">Supporting IDs:</span><span class="detail-val">${dec.supporting_image_ids}</span></div>
    </div>
  `;
  updateStep("decision", "active", `Generated final verdict and groundings. Ready for inspector review.`, decisionDetailsHtml);

  // --- Claim Conversation Panel ---
  chatContainer.innerHTML = "";
  const turns = trace.user_claim.split(" | ");
  turns.forEach(turn => {
    const parts = turn.split(/:\s(.*)/s);
    if (parts.length >= 2) {
      const sender = parts[0].trim();
      const text = parts[1].trim();
      
      const bubble = document.createElement("div");
      const isUser = ["customer", "cliente", "user"].some(term => sender.toLowerCase().includes(term));
      bubble.className = `chat-bubble ${isUser ? "user" : "agent"}`;
      
      bubble.innerHTML = `
        <span class="sender-label">${sender}</span>
        <span>${text}</span>
      `;
      chatContainer.appendChild(bubble);
    }
  });
  chatContainer.scrollTop = chatContainer.scrollHeight;

  // --- Risk Scorecard with Sources ---
  riskScoreVal.innerText = `Risk Score: ${fus.risk_score}`;
  riskFlagsList.innerHTML = "";
  
  const rBreakdown = document.getElementById("risk-breakdown");
  if (rBreakdown) {
    const past = fus.past_claim_count || 0;
    const accept = fus.accept_claim || 0;
    const mr = fus.manual_review_claim || 0;
    const rej = fus.rejected_claim || 0;
    const l90 = fus.last_90_days_claim_count || 0;
    const flags = fus.history_flags || "none";
    
    // Calculate penalties for display
    let penaltyText = "";
    let penaltyVal = 0;
    if (flags.includes("user_history_risk")) {
      penaltyVal += 3;
    }
    if (flags.includes("manual_review_required")) {
      penaltyVal += 5;
    }

    rBreakdown.innerHTML = `
      <div style="display: flex; flex-direction: column; gap: 0.25rem;">
        <div style="display: flex; justify-content: space-between;">
          <span>Rejections count:</span>
          <strong>${rej} (×4)</strong>
        </div>
        <div style="display: flex; justify-content: space-between;">
          <span>Prior manual reviews:</span>
          <strong>${mr} (×2)</strong>
        </div>
        <div style="display: flex; justify-content: space-between;">
          <span>Claims in last 90 days:</span>
          <strong>${l90} (×1)</strong>
        </div>
        <div style="display: flex; justify-content: space-between;">
          <span>History flags:</span>
          <span style="font-size:0.75rem; text-align:right;">${flags} (${penaltyVal > 0 ? '+' + penaltyVal : '0'})</span>
        </div>
        <div style="display: flex; justify-content: space-between; border-top: 1px dashed var(--border-color); padding-top: 0.25rem; font-weight: 600; color: var(--text-main);">
          <span>Calculation formula:</span>
          <span style="font-family: monospace;">(${rej}×4) + (${mr}×2) + (${l90}×1)${penaltyVal > 0 ? ' + ' + penaltyVal : ''} = ${fus.risk_score}</span>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: var(--text-muted); margin-top: 0.1rem;">
          <span>Total historical claims:</span>
          <span>${past} (${accept} accepted)</span>
        </div>
      </div>
    `;
  }

  if (fus.risk_flags_detail && fus.risk_flags_detail.length > 0) {
    fus.risk_flags_detail.forEach(item => {
      const row = document.createElement("div");
      row.className = "risk-flag-row";
      row.innerHTML = `
        <span class="risk-flag-pill">${item.flag.replace(/_/g, " ")}</span>
        <span class="risk-flag-source">${item.source}</span>
      `;
      riskFlagsList.appendChild(row);
    });
  } else {
    riskFlagsList.innerHTML = `
      <div class="no-risks-msg">
        <span>✅</span> No risk flags identified in this claim.
      </div>
    `;
  }

  // --- Visual Evidence Grid ---
  imagesGrid.innerHTML = "";
  
  imgPathsList.forEach((img_path, idx) => {
    const filename = img_path.split("/").pop();
    const imageId = filename.split(".")[0];
    const resolvedUrl = resolveImageUrl(img_path);

    const f = vlm[idx] || {};
    const qc = qcs[idx] || {};
    const isSupporting = dec.supporting_image_ids && dec.supporting_image_ids.includes(imageId);

    const card = document.createElement("div");
    card.className = "image-card";
    
    card.innerHTML = `
      <div class="image-container">
        <span class="image-id-badge">${imageId}</span>
        <img src="${resolvedUrl}" alt="Evidence ${imageId}" onerror="this.src='https://placehold.co/400x300/f1f5f9/475569?text=Image+not+found'">
      </div>
      <div class="image-details-box">
        <div class="image-specs">
          <div class="spec-item">
            <span class="label">Pre-check Specs</span>
            <span class="value" style="color: ${qc.valid_image ? "var(--success)" : "var(--danger)"}">
              ${qc.valid_image ? "VALID" : "FLAGGED"} (${qc.resolution ? qc.resolution[0]+'x'+qc.resolution[1] : 'checked'})
            </span>
          </div>
          <div class="spec-item">
            <span class="label">Blur Index</span>
            <span class="value">${qc.laplacian_var ? qc.laplacian_var.toFixed(1) : '0.0'} Var</span>
          </div>
        </div>
        <div class="vlm-insights">
          <h4>VLM Observations</h4>
          <div class="insight-row">
            <span class="text-secondary">Depicted Object</span>
            <span class="insight-val">${f.depicted_object || "unknown"}</span>
          </div>
          <div class="insight-row">
            <span class="text-secondary">Visible Parts</span>
            <span class="insight-val" style="font-size:0.7rem;">${f.visible_parts ? f.visible_parts.join(', ') : 'none'}</span>
          </div>
          <div class="insight-row">
            <span class="text-secondary">Visual Issue</span>
            <span class="insight-val">${f.issue_type || "none"} (${f.issue_part || "none"})</span>
          </div>
          <div class="insight-row">
            <span class="text-secondary">VLM Confidence</span>
            <div class="insight-val" style="display:flex; align-items:center; gap:0.35rem;">
              <span>${f.issue_confidence ? (f.issue_confidence * 100).toFixed(0)+'%' : '0%'}</span>
              <div class="confidence-bar-outer">
                <div class="confidence-bar-inner" style="width: ${f.issue_confidence ? f.issue_confidence * 100 : 0}px;"></div>
              </div>
            </div>
          </div>
          <div class="insight-row">
            <span class="text-secondary">Supporting Audit</span>
            <span class="insight-val" style="font-weight: 700; color: ${isSupporting ? "var(--success)" : "var(--text-muted)"}">
              ${isSupporting ? "✅ Grounding Image" : "❌ Not Supporting"}
            </span>
          </div>
        </div>
      </div>
    `;

    const imgEl = card.querySelector(".image-container img");
    imgEl.addEventListener("click", () => {
      modalImage.src = resolvedUrl;
      modalCaption.innerText = `Evidence: ${filename} (ID: ${imageId})`;
      imageModal.style.display = "block";
    });

    imagesGrid.appendChild(card);
  });
}

// Suggested Questions Chips Builder (Added Feature)
function renderSuggestedChips(trace) {
  suggestedChipsDiv.innerHTML = "";
  
  const status = trace.decision.claim_status || "unprocessed";
  
  // Adaptive chips
  const chips = [
    `Why was this marked as ${status.replace(/_/g, " ")}?`,
    `Which image mattered most for this decision?`
  ];
  
  // Show history risk question only if risk score > 0
  if (trace.fusion.risk_score > 0) {
    chips.push(`Why is the user risk score ${trace.fusion.risk_score}?`);
  } else {
    chips.push(`Explain the evidence contract rule.`);
  }

  chips.forEach(text => {
    const chip = document.createElement("button");
    chip.className = "suggested-chip";
    chip.innerText = text;
    chip.addEventListener("click", () => submitQuestion(text));
    suggestedChipsDiv.appendChild(chip);
  });
}

// Stepper helpers
function resetTraceStepper() {
  const steps = ["ingestion", "understanding", "quality", "vision", "fusion", "decision"];
  steps.forEach(step => {
    const el = document.getElementById(`step-${step}`);
    if (el) {
      el.className = "step-item";
      const bodyEl = el.querySelector(".step-content");
      const existingDetails = bodyEl.querySelector(".step-details");
      if (existingDetails) {
        bodyEl.removeChild(existingDetails);
      }
    }
  });
}

function updateStep(stepId, className, descText, detailsHtml = null) {
  const el = document.getElementById(`step-${stepId}`);
  if (!el) return;
  el.className = `step-item ${className}`;
  
  const descEl = el.querySelector(".step-desc");
  descEl.innerText = descText;
  
  if (detailsHtml) {
    const bodyEl = el.querySelector(".step-content");
    const parser = new DOMParser();
    const doc = parser.parseFromString(detailsHtml, "text/html");
    const detailsNode = doc.body.firstChild;
    bodyEl.appendChild(detailsNode);
  }
}
