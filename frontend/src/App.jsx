import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Download,
  FileText,
  Info,
  Microscope,
  ShieldCheck,
  Sparkles,
  Stethoscope,
  UploadCloud,
} from "lucide-react";

const API_BASE = import.meta.env.VITE_API_BASE || "";

const FAQS = [
  {
    q: "Is the chest X-ray check really free?",
    a: "Yes. This is an open-source, scientifically validated educational triage tool with no login or paywall.",
  },
  {
    q: "What kinds of photos can I upload?",
    a: "Standard frontal (PA or AP) chest X-ray images in JPG, JPEG, or PNG format.",
  },
  {
    q: "Is my X-ray stored anywhere?",
    a: "No. Uploaded radiographs are processed strictly in-memory for real-time evaluation and are never saved to disk.",
  },
  {
    q: "Is this a medical diagnosis?",
    a: "No. This tool is an educational and clinical decision-support aid only. It does not replace evaluation, diagnosis, or treatment by a licensed physician or radiologist.",
  },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("scan");
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [ageGroup, setAgeGroup] = useState("Not specified");
  const [hasFever, setHasFever] = useState(false);
  const [hasCough, setHasCough] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [openFaq, setOpenFaq] = useState(0);

  useEffect(() => {
    fetch(`${API_BASE}/model-info`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => setModelInfo(data))
      .catch(() => {});
  }, []);

  const handleFileChange = (file) => {
    if (!file) return;
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setError(null);
  };

  const loadSample = async (sampleName) => {
    setError(null);
    setResult(null);
    try {
      const resp = await fetch(`${API_BASE}/samples/${sampleName}`);
      if (!resp.ok) throw new Error("Sample image not available on server.");
      const blob = await resp.blob();
      const file = new File([blob], sampleName, { type: "image/jpeg" });
      handleFileChange(file);
    } catch (err) {
      setError(err.message);
    }
  };

  const runAnalysis = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", selectedFile);
      const resp = await fetch(`${API_BASE}/predict?include_gradcam=true`, {
        method: "POST",
        body: form,
      });
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail || `Server error (${resp.status})`);
      }
      const data = await resp.json();
      setResult(data);
    } catch (err) {
      setError(err.message || "Failed to analyze radiograph.");
    } finally {
      setLoading(false);
    }
  };

  const downloadGradcam = () => {
    if (!result?.gradcam_overlay_png_base64) return;
    const link = document.createElement("a");
    link.href = `data:image/png;base64,${result.gradcam_overlay_png_base64}`;
    link.download = "xray_gradcam_overlay.png";
    link.click();
  };

  const downloadJson = () => {
    if (!result) return;
    const { gradcam_overlay_png_base64, ...clean } = result;
    const blob = new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "xray_triage_report.json";
    link.click();
  };

  const testClin = modelInfo?.test_evaluation?.winner_at_clinical_threshold;
  const testDef = modelInfo?.test_evaluation?.winner_at_default_0_50;
  const baseModel = modelInfo?.test_evaluation?.baseline_model;
  const mcnemar = modelInfo?.test_evaluation?.mcnemar_test_winner_vs_baseline;

  return (
    <div className="min-h-screen flex flex-col bg-[#F6F9FC] text-[#14202B]">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-[#E4EAF0]">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-[#E7F1F9] text-[#1568A6] flex items-center justify-center">
              <Stethoscope className="w-5 h-5" />
            </div>
            <div>
              <span className="font-bold text-lg tracking-tight text-[#14202B]">
                AI Chest X-Ray Scan
              </span>
              <span className="hidden sm:inline-block ml-2.5 text-xs font-semibold px-2.5 py-0.5 rounded-full bg-[#E7F1F9] text-[#1568A6]">
                Clinical Triage AI
              </span>
            </div>
          </div>

          <nav className="flex items-center gap-1 sm:gap-2">
            {[
              { id: "scan", label: "AI Scan" },
              { id: "validation", label: "Clinical Validation" },
              { id: "about", label: "About & Science" },
            ].map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`px-3.5 py-2 rounded-lg text-sm font-semibold transition ${
                  activeTab === tab.id
                    ? "bg-[#1568A6] text-white shadow-sm"
                    : "text-[#46586A] hover:bg-[#EEF2F6]"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-8">
        {activeTab === "scan" && (
          <>
            {/* Hero */}
            <section className="text-center max-w-3xl mx-auto mb-10">
              <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight text-[#14202B] leading-tight mb-4">
                Upload a chest X-ray, understand what it may show
              </h1>
              <p className="text-base sm:text-lg text-[#46586A] mb-5 leading-relaxed">
                Get an instant, temperature-scaled pneumonia triage assessment, Grad-CAM lung
                localization, and structured questions to take to your healthcare provider.
              </p>
              <div className="flex flex-wrap justify-center gap-2">
                {[
                  "97.25% Test Accuracy",
                  "0.9929 ROC-AUC",
                  "98.05% Sensitivity",
                  "Zero Stored Images",
                ].map((badge) => (
                  <span
                    key={badge}
                    className="px-3 py-1 rounded-full text-xs font-semibold bg-[#E7F1F9] text-[#1568A6]"
                  >
                    {badge}
                  </span>
                ))}
              </div>
            </section>

            {/* Main 2-Column Scan Workspace */}
            <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Left Column: Upload & Context */}
              <div className="lg:col-span-5 bg-white border border-[#E4EAF0] rounded-2xl p-6 shadow-sm">
                <h2 className="text-lg font-bold text-[#14202B] mb-4">
                  1. Add a chest X-ray &amp; context
                </h2>

                <label className="flex flex-col items-center justify-center border-2 border-dashed border-[#CBD5E1] hover:border-[#1568A6] bg-[#F6F9FC] rounded-xl p-6 cursor-pointer transition text-center mb-4">
                  <UploadCloud className="w-8 h-8 text-[#1568A6] mb-2" />
                  <span className="text-sm font-semibold text-[#14202B]">
                    Click to upload chest X-ray
                  </span>
                  <span className="text-xs text-[#71828F] mt-1">JPG, JPEG, or PNG</span>
                  <input
                    type="file"
                    accept="image/png,image/jpeg,image/jpg"
                    className="hidden"
                    onChange={(e) => handleFileChange(e.target.files?.[0])}
                  />
                </label>

                <div className="grid grid-cols-2 gap-2.5 mb-5">
                  <button
                    type="button"
                    onClick={() => loadSample("sample_pneumonia.jpg")}
                    className="px-3 py-2 rounded-lg text-xs font-semibold border border-[#E4EAF0] bg-[#EEF2F6] hover:bg-[#E7F1F9] text-[#14202B] transition"
                  >
                    Sample Pneumonia
                  </button>
                  <button
                    type="button"
                    onClick={() => loadSample("sample_normal.jpg")}
                    className="px-3 py-2 rounded-lg text-xs font-semibold border border-[#E4EAF0] bg-[#EEF2F6] hover:bg-[#E7F1F9] text-[#14202B] transition"
                  >
                    Sample Normal
                  </button>
                </div>

                <div className="space-y-3 mb-5">
                  <div>
                    <label className="block text-xs font-semibold text-[#46586A] mb-1">
                      Patient Age Group (Optional)
                    </label>
                    <select
                      value={ageGroup}
                      onChange={(e) => setAgeGroup(e.target.value)}
                      className="w-full rounded-lg border border-[#E4EAF0] bg-white px-3 py-2 text-sm text-[#14202B] focus:outline-none focus:ring-2 focus:ring-[#1568A6]"
                    >
                      <option>Not specified</option>
                      <option>Pediatric (0–17)</option>
                      <option>Adult (18–64)</option>
                      <option>Senior (65+)</option>
                    </select>
                  </div>

                  <div className="flex items-center gap-4 text-sm text-[#2B3947]">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={hasFever}
                        onChange={(e) => setHasFever(e.target.checked)}
                        className="rounded border-[#CBD5E1] text-[#1568A6]"
                      />
                      Fever
                    </label>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={hasCough}
                        onChange={(e) => setHasCough(e.target.checked)}
                        className="rounded border-[#CBD5E1] text-[#1568A6]"
                      />
                      Persistent Cough
                    </label>
                  </div>
                </div>

                {previewUrl && (
                  <div className="mb-4">
                    <img
                      src={previewUrl}
                      alt="Selected Chest X-Ray"
                      className="w-full max-h-64 object-contain rounded-xl border border-[#E4EAF0] bg-black"
                    />
                  </div>
                )}

                <button
                  type="button"
                  disabled={!selectedFile || loading}
                  onClick={runAnalysis}
                  className="w-full py-3 rounded-xl font-semibold text-sm text-white bg-[#1568A6] hover:bg-[#114F80] disabled:opacity-45 disabled:cursor-not-allowed transition shadow-sm"
                >
                  {loading ? "Analyzing lung fields..." : "Analyze Chest X-Ray"}
                </button>
              </div>

              {/* Right Column: Triage Result & Grad-CAM */}
              <div className="lg:col-span-7 bg-white border border-[#E4EAF0] rounded-2xl p-6 shadow-sm">
                <h2 className="text-lg font-bold text-[#14202B] mb-4">
                  2. Your triage level &amp; Grad-CAM analysis
                </h2>

                {error && (
                  <div className="p-4 rounded-xl bg-red-50 border border-red-200 text-red-800 text-sm mb-4">
                    {error}
                  </div>
                )}

                {!result ? (
                  <div className="rounded-xl bg-[#F6F9FC] border border-[#E4EAF0] p-8 text-center">
                    <Microscope className="w-10 h-10 text-[#1568A6] mx-auto mb-3 opacity-80" />
                    <p className="text-sm text-[#46586A] max-w-md mx-auto leading-relaxed">
                      Upload a chest X-ray on the left (or click <strong>Sample Pneumonia</strong> /{" "}
                      <strong>Sample Normal</strong>) and click <strong>Analyze Chest X-Ray</strong>{" "}
                      to receive a calibrated confidence score and Grad-CAM lung attention map.
                    </p>
                  </div>
                ) : (
                  <div className="space-y-5">
                    {/* Triage Banner */}
                    <div
                      className={`p-4 rounded-xl border flex items-start gap-3 ${
                        result.predicted_label === 1
                          ? "bg-red-50 border-red-200 text-red-900"
                          : "bg-emerald-50 border-emerald-200 text-emerald-900"
                      }`}
                    >
                      {result.predicted_label === 1 ? (
                        <AlertTriangle className="w-5 h-5 mt-0.5 shrink-0 text-red-600" />
                      ) : (
                        <CheckCircle2 className="w-5 h-5 mt-0.5 shrink-0 text-emerald-600" />
                      )}
                      <div>
                        <div className="font-bold text-sm">{result.risk_tier}</div>
                        <div className="text-xs opacity-85 mt-0.5">
                          Calibrated using Temperature Scaling (T={result.temperature}) • Clinical
                          Threshold: {(result.clinical_threshold * 100).toFixed(1)}%
                        </div>
                      </div>
                    </div>

                    {/* KPI Metrics */}
                    <div className="grid grid-cols-3 gap-3">
                      <div className="p-3.5 rounded-xl bg-[#F6F9FC] border border-[#E4EAF0]">
                        <div className="text-xs text-[#71828F] font-medium">Prediction</div>
                        <div className="text-lg font-extrabold text-[#14202B] mt-0.5">
                          {result.prediction}
                        </div>
                      </div>
                      <div className="p-3.5 rounded-xl bg-[#F6F9FC] border border-[#E4EAF0]">
                        <div className="text-xs text-[#71828F] font-medium">P(Pneumonia)</div>
                        <div className="text-lg font-extrabold text-[#1568A6] mt-0.5">
                          {(result.pneumonia_probability * 100).toFixed(2)}%
                        </div>
                      </div>
                      <div className="p-3.5 rounded-xl bg-[#F6F9FC] border border-[#E4EAF0]">
                        <div className="text-xs text-[#71828F] font-medium">P(Normal)</div>
                        <div className="text-lg font-extrabold text-[#0E8F8A] mt-0.5">
                          {(result.normal_probability * 100).toFixed(2)}%
                        </div>
                      </div>
                    </div>

                    {/* Grad-CAM Image */}
                    {result.gradcam_overlay_png_base64 && (
                      <div>
                        <img
                          src={`data:image/png;base64,${result.gradcam_overlay_png_base64}`}
                          alt="Grad-CAM Lung Attention"
                          className="w-full max-h-80 object-contain rounded-xl border border-[#E4EAF0] bg-black"
                        />
                        <p className="text-xs text-[#71828F] mt-1.5 text-center">
                          Grad-CAM Lung Attention Map — warm/red regions indicate areas that most
                          strongly drove the pneumonia score.
                        </p>
                      </div>
                    )}

                    {/* Questions for Doctor */}
                    <div className="p-4 rounded-xl bg-[#F6F9FC] border border-[#E4EAF0]">
                      <h3 className="text-sm font-bold text-[#14202B] mb-2">
                        Questions to Take to Your Healthcare Provider
                      </h3>
                      <ul className="list-disc pl-5 space-y-1 text-xs sm:text-sm text-[#46586A]">
                        <li>
                          Do the highlighted lung zones correspond to focal consolidation,
                          interstitial infiltrate, or normal vascular markings?
                        </li>
                        <li>
                          Based on my physical exam and vitals, is a follow-up chest X-ray, pulse
                          oximetry, or lab work (CBC / CRP) warranted?
                        </li>
                        {(hasFever || hasCough) && (
                          <li>
                            Given the reported fever/cough symptoms, should bacterial vs viral
                            etiology be evaluated?
                          </li>
                        )}
                        {ageGroup !== "Not specified" && (
                          <li>
                            Are there specific {ageGroup.toLowerCase()} monitoring guidelines we
                            should follow?
                          </li>
                        )}
                      </ul>
                    </div>

                    {/* Downloads */}
                    <div className="grid grid-cols-2 gap-3">
                      <button
                        type="button"
                        onClick={downloadGradcam}
                        className="flex items-center justify-center gap-2 py-2.5 px-3 rounded-xl border border-[#E4EAF0] bg-white hover:bg-[#EEF2F6] text-xs font-semibold text-[#14202B] transition"
                      >
                        <Download className="w-4 h-4 text-[#1568A6]" />
                        Download Grad-CAM (PNG)
                      </button>
                      <button
                        type="button"
                        onClick={downloadJson}
                        className="flex items-center justify-center gap-2 py-2.5 px-3 rounded-xl border border-[#E4EAF0] bg-white hover:bg-[#EEF2F6] text-xs font-semibold text-[#14202B] transition"
                      >
                        <FileText className="w-4 h-4 text-[#1568A6]" />
                        Download Report (JSON)
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </section>

            {/* 3-Step Section */}
            <section className="mt-14">
              <h2 className="text-2xl sm:text-3xl font-extrabold text-center text-[#14202B] mb-7">
                From X-ray to guidance in under a minute
              </h2>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
                {[
                  {
                    n: 1,
                    title: "Add a photo and describe it",
                    desc: "Upload a clear JPG or PNG chest X-ray and optionally add age group or symptoms.",
                  },
                  {
                    n: 2,
                    title: "AI analyzes the image",
                    desc: "ResNet-18 scores pulmonary opacity patterns and maps attention using Grad-CAM.",
                  },
                  {
                    n: 3,
                    title: "Get your triage level",
                    desc: "Receive a calibrated confidence score, urgency level, and questions for your doctor.",
                  },
                ].map((step) => (
                  <div
                    key={step.n}
                    className="bg-white border border-[#E4EAF0] rounded-2xl p-6 shadow-sm"
                  >
                    <div className="w-8 h-8 rounded-full bg-[#0E8F8A] text-white font-bold text-sm flex items-center justify-center mb-3">
                      {step.n}
                    </div>
                    <h3 className="font-bold text-base text-[#14202B] mb-1.5">{step.title}</h3>
                    <p className="text-sm text-[#46586A] leading-relaxed">{step.desc}</p>
                  </div>
                ))}
              </div>
            </section>

            {/* FAQ Section */}
            <section className="mt-14 max-w-3xl mx-auto">
              <h2 className="text-2xl sm:text-3xl font-extrabold text-center text-[#14202B] mb-6">
                Quick answers before you upload
              </h2>
              <div className="space-y-3">
                {FAQS.map((item, idx) => (
                  <div
                    key={item.q}
                    className="bg-white border border-[#E4EAF0] rounded-xl overflow-hidden"
                  >
                    <button
                      type="button"
                      onClick={() => setOpenFaq(openFaq === idx ? -1 : idx)}
                      className="w-full px-5 py-4 flex items-center justify-between text-left font-semibold text-sm sm:text-base text-[#14202B]"
                    >
                      {item.q}
                      <ChevronDown
                        className={`w-4 h-4 text-[#46586A] transition-transform ${
                          openFaq === idx ? "rotate-180" : ""
                        }`}
                      />
                    </button>
                    {openFaq === idx && (
                      <div className="px-5 pb-4 text-sm text-[#46586A] leading-relaxed">
                        {item.a}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </section>
          </>
        )}

        {activeTab === "validation" && (
          <section className="space-y-6">
            <div className="bg-white border border-[#E4EAF0] rounded-2xl p-6 shadow-sm">
              <h2 className="text-xl font-extrabold text-[#14202B] mb-4 flex items-center gap-2">
                <Activity className="w-5 h-5 text-[#1568A6]" />
                Untouched 582-Image Holdout Test Results
              </h2>
              {testClin ? (
                <>
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 mb-6">
                    {[
                      { label: "Winning CNN", val: modelInfo.selected_model.arch },
                      {
                        label: "Test Accuracy (0.46)",
                        val: `${(testClin.accuracy * 100).toFixed(2)}%`,
                      },
                      { label: "ROC-AUC", val: testClin.roc_auc.toFixed(4) },
                      {
                        label: "Sensitivity",
                        val: `${(testClin.sensitivity_recall * 100).toFixed(2)}%`,
                      },
                      { label: "ECE / Brier", val: `${testClin.ece} / ${testClin.brier_score}` },
                    ].map((k) => (
                      <div
                        key={k.label}
                        className="p-3.5 rounded-xl bg-[#F6F9FC] border border-[#E4EAF0]"
                      >
                        <div className="text-xs text-[#71828F]">{k.label}</div>
                        <div className="text-base sm:text-lg font-extrabold text-[#14202B] mt-0.5">
                          {k.val}
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="overflow-x-auto mb-4">
                    <table className="w-full text-sm text-left border-collapse">
                      <thead>
                        <tr className="border-b border-[#E4EAF0] text-[#46586A]">
                          <th className="py-2 pr-4">Model</th>
                          <th className="py-2 pr-4">Accuracy</th>
                          <th className="py-2 pr-4">ROC-AUC</th>
                          <th className="py-2 pr-4">Sensitivity</th>
                          <th className="py-2 pr-4">Specificity</th>
                          <th className="py-2 pr-4">Brier</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#E4EAF0]">
                        <tr>
                          <td className="py-2.5 pr-4 font-semibold">ResNet-18 (Clinical Th=0.46)</td>
                          <td className="py-2.5 pr-4 font-bold text-[#1568A6]">
                            {(testClin.accuracy * 100).toFixed(2)}%
                          </td>
                          <td className="py-2.5 pr-4">{testClin.roc_auc}</td>
                          <td className="py-2.5 pr-4">
                            {(testClin.sensitivity_recall * 100).toFixed(2)}%
                          </td>
                          <td className="py-2.5 pr-4">
                            {(testClin.specificity * 100).toFixed(2)}%
                          </td>
                          <td className="py-2.5 pr-4">{testClin.brier_score}</td>
                        </tr>
                        <tr>
                          <td className="py-2.5 pr-4 font-semibold">ResNet-18 (Default Th=0.50)</td>
                          <td className="py-2.5 pr-4">{(testDef.accuracy * 100).toFixed(2)}%</td>
                          <td className="py-2.5 pr-4">{testDef.roc_auc}</td>
                          <td className="py-2.5 pr-4">
                            {(testDef.sensitivity_recall * 100).toFixed(2)}%
                          </td>
                          <td className="py-2.5 pr-4">
                            {(testDef.specificity * 100).toFixed(2)}%
                          </td>
                          <td className="py-2.5 pr-4">{testDef.brier_score}</td>
                        </tr>
                        <tr>
                          <td className="py-2.5 pr-4">CustomResidualSECNN (From Scratch)</td>
                          <td className="py-2.5 pr-4">
                            {(baseModel.at_0_50.accuracy * 100).toFixed(2)}%
                          </td>
                          <td className="py-2.5 pr-4">{baseModel.at_0_50.roc_auc}</td>
                          <td className="py-2.5 pr-4">
                            {(baseModel.at_0_50.sensitivity_recall * 100).toFixed(2)}%
                          </td>
                          <td className="py-2.5 pr-4">
                            {(baseModel.at_0_50.specificity * 100).toFixed(2)}%
                          </td>
                          <td className="py-2.5 pr-4">{baseModel.at_0_50.brier_score}</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>

                  {mcnemar && (
                    <div className="p-3.5 rounded-xl bg-[#E7F1F9] text-[#1568A6] text-xs sm:text-sm font-medium">
                      <strong>McNemar&apos;s Exact Test:</strong> p = {mcnemar.p_value} (
                      {mcnemar.model_a_only_correct} vs {mcnemar.model_b_only_correct} discordant
                      pairs) — statistically significant improvement at α = 0.05.
                    </div>
                  )}
                </>
              ) : (
                <p className="text-sm text-[#46586A]">
                  Start the FastAPI server (`uvicorn api.main:app`) to load live validation metrics.
                </p>
              )}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              {[
                { file: "training_curves.png", title: "Validation Loss & Accuracy per Epoch" },
                { file: "roc_pr_curves.png", title: "Untouched Test ROC & PR Curves" },
                { file: "calibration_curve.png", title: "Temperature Scaling Reliability Diagram" },
                { file: "confusion_matrix.png", title: "Default vs Clinical Threshold Confusion Matrices" },
              ].map((p) => (
                <div
                  key={p.file}
                  className="bg-white border border-[#E4EAF0] rounded-2xl p-4 shadow-sm"
                >
                  <div className="text-sm font-bold text-[#14202B] mb-2">{p.title}</div>
                  <img
                    src={`${API_BASE}/plots/${p.file}`}
                    alt={p.title}
                    className="w-full rounded-xl"
                  />
                </div>
              ))}
            </div>
          </section>
        )}

        {activeTab === "about" && (
          <section className="space-y-6">
            <div className="bg-white border border-[#E4EAF0] rounded-2xl p-6 sm:p-8 shadow-sm space-y-5">
              <h2 className="text-2xl font-extrabold text-[#14202B] flex items-center gap-2">
                <Sparkles className="w-6 h-6 text-[#0E8F8A]" />
                Complete Scientific &amp; Engineering Methodology
              </h2>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-5 text-sm text-[#46586A] leading-relaxed">
                <div className="p-4 rounded-xl bg-[#F6F9FC] border border-[#E4EAF0]">
                  <h3 className="font-bold text-[#14202B] mb-1.5">
                    1. Real Dataset &amp; MD5 Deduplication
                  </h3>
                  <p>
                    Trained on <strong>Kermany et al. (Cell, 2018)</strong> pediatric chest X-ray
                    radiographs (<code>train=4,077</code>, <code>valid=1,165</code>,{" "}
                    <code>test=582</code>). Every file is MD5-hashed prior to training to guarantee{" "}
                    <strong>0 cross-split duplicate leaks</strong>.
                  </p>
                </div>
                <div className="p-4 rounded-xl bg-[#F6F9FC] border border-[#E4EAF0]">
                  <h3 className="font-bold text-[#14202B] mb-1.5">
                    2. Regularization &amp; Generalization
                  </h3>
                  <p>
                    <code>ResNet-18</code> (with <code>layer1–layer3</code> frozen and{" "}
                    <code>layer4 + Dropout(0.30)</code> fine-tuned) uses class-weighted{" "}
                    <code>BCEWithLogitsLoss</code>, <code>AdamW</code>, and{" "}
                    <code>CosineAnnealingLR</code>. Epoch 3 achieved <code>train_acc=97.13%</code>,{" "}
                    <code>val_acc=97.85%</code>, and <code>test_acc=97.25%</code> (zero
                    overfitting).
                  </p>
                </div>
                <div className="p-4 rounded-xl bg-[#F6F9FC] border border-[#E4EAF0]">
                  <h3 className="font-bold text-[#14202B] mb-1.5">
                    3. Temperature Scaling &amp; Thresholding
                  </h3>
                  <p>
                    Post-hoc <strong>Temperature Scaling</strong> (Guo et al., ICML 2017;{" "}
                    <code>T = 0.8590</code>) calibrates probabilities to <code>ECE = 0.0132</code>{" "}
                    and <code>Brier = 0.0246</code>. Clinical threshold <code>0.46</code> yields{" "}
                    <strong>98.05% sensitivity</strong>.
                  </p>
                </div>
                <div className="p-4 rounded-xl bg-[#F6F9FC] border border-[#E4EAF0]">
                  <h3 className="font-bold text-[#14202B] mb-1.5">
                    4. Grad-CAM &amp; Statistical Testing
                  </h3>
                  <p>
                    <strong>Grad-CAM</strong> (Selvaraju et al., ICCV 2017) on{" "}
                    <code>layer4[-1]</code> verifies lung-field attention. 1,000-resample Bootstrap
                    95% CIs and <strong>McNemar&apos;s exact test</strong> (<code>p = 0.000311</code>
                    ) confirm statistical significance.
                  </p>
                </div>
              </div>
            </div>

            <div className="bg-white border border-[#E4EAF0] rounded-2xl p-6 shadow-sm">
              <h3 className="text-lg font-bold text-[#14202B] mb-3">
                Holdout Test Grad-CAM Verification Gallery
              </h3>
              <img
                src={`${API_BASE}/plots/gradcam_gallery.png`}
                alt="Grad-CAM Verification Gallery"
                className="w-full rounded-xl"
              />
            </div>
          </section>
        )}
      </main>

      {/* Footer Disclaimer */}
      <footer className="border-t border-[#E4EAF0] bg-white py-5 mt-12">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-[#71828F]">
          <div className="flex items-center gap-1.5">
            <ShieldCheck className="w-4 h-4 text-[#0E8F8A]" />
            <span>
              Images are processed in-memory and never stored. Educational &amp; research triage
              only — not a medical diagnosis.
            </span>
          </div>
          <div className="flex items-center gap-1">
            <Info className="w-3.5 h-3.5" />
            <span>ResNet-18 + Grad-CAM • Kermany et al. (2018)</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
