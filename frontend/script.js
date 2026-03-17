/**
 * script.js
 * ---------
 * Handles all frontend logic for the Fake Job Detector:
 *  - API health check and status badge
 *  - Demo data injection
 *  - Form submit → POST /predict
 *  - Rendering the prediction result
 */

// ── API Base URL ───────────────────────────────────────────────────────────────
// When running via Docker / production, frontend is served by the same FastAPI
// server, so relative URLs work. Adjust if running separately.
const API_BASE = "http://127.0.0.1:8000";                      // same origin (Docker / uvicorn)

// ── DOM References ─────────────────────────────────────────────────────────────
const statusDot      = document.getElementById("statusDot");
const statusText     = document.getElementById("statusText");
const analyzeBtn     = document.getElementById("analyzeBtn");
const resultCard     = document.getElementById("resultCard");
const loadingOverlay = document.getElementById("loadingOverlay");
const resetBtn       = document.getElementById("resetBtn");
const demoRealBtn    = document.getElementById("demoReal");
const demofakeBtn    = document.getElementById("demoFake");
const clearBtn       = document.getElementById("clearBtn");

// Form fields
const fields = {
  title:           document.getElementById("title"),
  location:        document.getElementById("location"),
  industry:        document.getElementById("industry"),
  salary_range:    document.getElementById("salary_range"),
  company_profile: document.getElementById("company_profile"),
  description:     document.getElementById("description"),
  requirements:    document.getElementById("requirements"),
  benefits:        document.getElementById("benefits"),
};

// ── Health Check ───────────────────────────────────────────────────────────────
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(4000) });
    const data = await res.json();

    if (data.model_loaded) {
      statusDot.classList.add("online");
      statusText.textContent = "Model Ready";
    } else {
      statusDot.classList.remove("online");
      statusDot.classList.add("offline");
      statusText.textContent = "Model Not Loaded";
    }
  } catch {
    statusDot.classList.add("offline");
    statusText.textContent = "API Offline";
  }
}

// Run on load, then every 30 s
checkHealth();
setInterval(checkHealth, 30_000);

// ── Demo Data ──────────────────────────────────────────────────────────────────
const REAL_JOB = {
  title:           "Software Engineer — Full Stack",
  location:        "San Francisco, CA, USA",
  industry:        "Information Technology",
  salary_range:    "$120,000 – $160,000",
  company_profile: "TechCorp Inc. is a publicly traded SaaS company founded in 2010, headquartered in San Francisco. We build enterprise workflow automation tools used by over 5,000 businesses globally. We are an equal-opportunity employer committed to diversity and inclusion.",
  description:     "We are looking for a passionate Full Stack Software Engineer to join our growing product team. You will design, develop, and maintain scalable web applications. You will collaborate closely with product managers, designers, and other engineers to ship features that delight our customers. Day-to-day responsibilities include writing clean, well-tested code in React and Node.js, participating in code reviews, and contributing to architectural decisions.",
  requirements:    "Bachelor's degree in Computer Science or related field. 3+ years of professional experience with React and Node.js. Strong understanding of REST APIs and database design. Experience with AWS or GCP. Excellent communication skills.",
  benefits:        "Competitive salary and equity package. Comprehensive health, dental, and vision insurance. 401(k) with 4% company match. Flexible remote work policy. Annual learning stipend of $2,000. 20 days PTO plus 10 company holidays.",
};

const FAKE_JOB = {
  title:           "Work From Home Data Entry — Earn $500/day GUARANTEED",
  location:        "",
  industry:        "",
  salary_range:    "$500 per day guaranteed",
  company_profile: "We are a leading company. We offer exclusive opportunities.",
  description:     "AMAZING opportunity to earn HUGE money working from home! No experience needed! Set your own hours! Start immediately! We pay you $500 per day just for entering data on your computer. This is 100% REAL and LEGITIMATE. Contact us today to get started. Limited spots available! Act now! Send us your personal information to register.",
  requirements:    "No experience required. Must be 18 or older. Must have internet access. Send us your bank account details for direct deposit setup.",
  benefits:        "Unlimited earning potential! Work from anywhere! Be your own boss! Huge bonuses! No boss!",
};

demoRealBtn.addEventListener("click", () => fillForm(REAL_JOB));
demofakeBtn.addEventListener("click", () => fillForm(FAKE_JOB));
clearBtn.addEventListener("click",    () => fillForm({ title:"",location:"",industry:"",salary_range:"",company_profile:"",description:"",requirements:"",benefits:"" }));

function fillForm(data) {
  for (const [key, el] of Object.entries(fields)) {
    el.value = data[key] ?? "";
  }
  // Hide result if showing
  resultCard.classList.add("hidden");
}

// ── Form Submission ────────────────────────────────────────────────────────────
analyzeBtn.addEventListener("click", submitForm);

async function submitForm() {
  const payload = {};
  for (const [key, el] of Object.entries(fields)) {
    payload[key] = el.value.trim();
  }

  // Require at least a description
  if (!payload.description && !payload.title) {
    shakeButton();
    showToast("Please enter at least a job title or description.");
    return;
  }

  // Show loading spinner
  loadingOverlay.classList.remove("hidden");
  resultCard.classList.add("hidden");

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
  let errMsg = `HTTP ${res.status}`;

  try {

    const err = await res.json();
    errMsg = err.detail || errMsg;
  } catch {}

  throw new Error(errMsg);
}

    let data;

try {
  data = await res.json();
} catch (e) {
  showToast("Server returned invalid response.");
  console.error(e);
  return;
}

renderResult(data);

  } catch (err) {
    showToast(`Error: ${err.message}`);
  } finally {
    loadingOverlay.classList.add("hidden");
  }
}

// ── Render Result ──────────────────────────────────────────────────────────────
function renderResult(data) {
  const isFake = data.label === "FAKE";
  const probFake = data.probability;         // 0 – 1
  const pct = (probFake * 100).toFixed(1);   // percentage string

  // ── Verdict badge ──
  const badge = document.getElementById("verdictBadge");
  badge.className = `verdict-badge ${isFake ? "fake" : "real"}`;
  document.getElementById("verdictIcon").textContent  = isFake ? "⚠️" : "✅";
  document.getElementById("verdictLabel").textContent = isFake ? "FAKE JOB" : "REAL JOB";

  // ── Meter ──
  document.getElementById("probPercent").textContent = `${pct}% FAKE`;
  const fill   = document.getElementById("meterFill");
  const thumb  = document.getElementById("meterThumb");

  // Animate after next frame so transition fires
  requestAnimationFrame(() => {
    fill.style.width      = `${pct}%`;
    fill.style.background = isFake
      ? `linear-gradient(to right, #888, #e53e3e)`
      : `linear-gradient(to right, #38a169, #888)`;
    thumb.style.left = `${pct}%`;
  });

  document.getElementById("meterCaption").textContent =
    `Fraud probability: ${pct}% — Threshold: 50%`;

  // ── Stats ──
  document.getElementById("statProb").textContent = `${pct}%`;
  document.getElementById("statConf").textContent = `${data.confidence.toFixed(1)}%`;

  // ── Message ──
  const msgEl = document.getElementById("verdictMessage");
  msgEl.textContent  = data.message;
  msgEl.className    = `verdict-message ${isFake ? "fake" : "real"}`;

  // ── Tips ──
  const tipsBox = document.getElementById("tipsBox");
  isFake ? tipsBox.classList.remove("hidden") : tipsBox.classList.add("hidden");

  // ── Show result card ──
  resultCard.classList.remove("hidden");
  resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ── Reset ──────────────────────────────────────────────────────────────────────
resetBtn.addEventListener("click", () => {
  resultCard.classList.add("hidden");
  window.scrollTo({ top: 0, behavior: "smooth" });
});

// ── Helpers ────────────────────────────────────────────────────────────────────
function shakeButton() {
  analyzeBtn.style.animation = "none";
  analyzeBtn.offsetHeight;    // reflow
  analyzeBtn.style.animation = "shake 0.4s ease";
  setTimeout(() => (analyzeBtn.style.animation = ""), 500);
}

// Inject shake keyframe dynamically (avoids editing CSS)
const shakeStyle = document.createElement("style");
shakeStyle.textContent = `
  @keyframes shake {
    0%,100%{ transform: translateX(0); }
    20%{ transform: translateX(-6px); }
    40%{ transform: translateX(6px); }
    60%{ transform: translateX(-4px); }
    80%{ transform: translateX(4px); }
  }
`;
document.head.appendChild(shakeStyle);

function showToast(msg) {
  // Simple toast notification
  const toast = document.createElement("div");
  toast.textContent = msg;
  Object.assign(toast.style, {
    position: "fixed", bottom: "24px", left: "50%",
    transform: "translateX(-50%)",
    background: "#1e2329", color: "#e8eaed",
    border: "1px solid #f5a623",
    padding: "12px 24px", borderRadius: "4px",
    fontFamily: "'Space Mono', monospace", fontSize: "13px",
    zIndex: "999", boxShadow: "0 4px 20px rgba(0,0,0,0.5)",
    animation: "slideUp 0.3s ease",
    maxWidth: "90vw", textAlign: "center",
  });
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 4000);
}
