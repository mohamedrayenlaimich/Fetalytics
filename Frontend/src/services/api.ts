import {
  AnalysisJobRecord,
  ClinicalReportRecord,
  DatasetRecord,
  MeasurementRecord,
  ModelVersionRecord,
} from "../types/api";

const envObj = (
  import.meta as unknown as {
    env?: { VITE_API_URL?: string };
  }
).env;

const API_BASE = envObj?.VITE_API_URL || "http://127.0.0.1:8000/api/v1";

// A browser bundle is public. Keep the temporary shared key in tab-scoped storage.
const API_KEY_STORAGE = "fetalytics_api_key";

export function setApiKey(value: string): void {
  if (typeof window === "undefined") return;
  const key = value.trim();
  if (key) window.sessionStorage.setItem(API_KEY_STORAGE, key);
  else window.sessionStorage.removeItem(API_KEY_STORAGE);
}

function authHeaders(): Record<string, string> {
  if (typeof window === "undefined") return {};
  const key = window.sessionStorage.getItem(API_KEY_STORAGE);
  return key ? { "X-API-Key": key } : {};
}

async function apiFetch(input: RequestInfo | URL, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  for (const [name, value] of Object.entries(authHeaders())) headers.set(name, value);
  return fetch(input, { ...init, headers });
}

export async function fetchDatasets(): Promise<DatasetRecord[]> {
  const res = await apiFetch(`${API_BASE}/datasets/`);
  if (!res.ok) throw new Error(`Failed to load datasets (${res.status})`);
  return res.json();
}

export async function fetchModelVersions(): Promise<ModelVersionRecord[]> {
  const res = await apiFetch(`${API_BASE}/models/versions`);
  if (!res.ok) throw new Error(`Failed to load model versions (${res.status})`);
  return res.json();
}

export async function fetchJobs(): Promise<AnalysisJobRecord[]> {
  const res = await apiFetch(`${API_BASE}/jobs/`);
  if (!res.ok) throw new Error(`Failed to load analysis jobs (${res.status})`);
  return res.json();
}

export async function fetchJobDetail(jobId: number): Promise<AnalysisJobRecord> {
  const res = await apiFetch(`${API_BASE}/jobs/${jobId}`);
  if (!res.ok) throw new Error(`Failed to fetch job #${jobId} (${res.status})`);
  return res.json();
}

export async function fetchJobMeasurements(jobId: number): Promise<MeasurementRecord[]> {
  const res = await apiFetch(`${API_BASE}/jobs/${jobId}/measurements`);
  if (!res.ok) throw new Error(`Failed to fetch measurements for job #${jobId}`);
  return res.json();
}

export async function fetchJobReport(jobId: number): Promise<Record<string, unknown>> {
  const res = await apiFetch(`${API_BASE}/jobs/${jobId}/report`);
  if (!res.ok) throw new Error(`Failed to fetch report for job #${jobId}`);
  return res.json();
}

export async function fetchReviewerReports(sessionId: number): Promise<ClinicalReportRecord[]> {
  const res = await apiFetch(`${API_BASE}/reports/?session_id=${sessionId}&limit=100`);
  if (!res.ok) throw new Error(`Failed to load reviewer drafts (${res.status})`);
  return res.json();
}

export interface ReviewerDraftPayload {
  scan_id: number;
  session_id: number;
  report_title: string;
  clinical_findings: string;
  recommendations: string;
  summary_metrics: {
    source: "analysis_job";
    analysis_job_id: number;
    model_measurements: MeasurementRecord[];
  };
  status: "draft";
}

export async function saveReviewerDraft(
  reportId: number | null,
  payload: ReviewerDraftPayload
): Promise<ClinicalReportRecord> {
  const url = reportId === null
    ? `${API_BASE}/reports/`
    : `${API_BASE}/reports/${reportId}`;
  const res = await apiFetch(url, {
    method: reportId === null ? "POST" : "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || `Failed to save draft (${res.status})`);
  }
  return res.json();
}

export interface CopilotResponse {
  success: boolean;
  model_used?: string;
  clinical_impression?: string;
  disclaimer?: string;
  error?: string;
}

export async function fetchJobCopilot(jobId: number): Promise<CopilotResponse> {
  const res = await apiFetch(`${API_BASE}/jobs/${jobId}/copilot`, {
    method: "POST",
  });
  if (!res.ok) {
    const errBody = await res.text();
    throw new Error(errBody || `Copilot analysis failed (${res.status})`);
  }
  return res.json();
}

export function getJobMediaUrl(
  jobId: number,
  kind: "original" | "annotated" | "keyframe"
): string {
  return `${API_BASE}/jobs/${jobId}/media/${kind}`;
}

export async function fetchJobMedia(
  jobId: number,
  kind: "original" | "annotated" | "keyframe"
): Promise<Blob> {
  const res = await apiFetch(getJobMediaUrl(jobId, kind));
  if (!res.ok) throw new Error(`Failed to load ${kind} media (${res.status})`);
  return res.blob();
}

export function uploadAndAnalyzeWithProgress(
  file: File,
  patientAnonymizedId: string,
  pixelSpacingMm: number | null,
  frameStep: number,
  onUploadProgress: (percent: number) => void
): Promise<AnalysisJobRecord> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/jobs/analyze`);
    Object.entries(authHeaders()).forEach(([name, value]) => xhr.setRequestHeader(name, value));

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) {
        onUploadProgress(Math.round((ev.loaded / ev.total) * 100));
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText));
        } catch (err) {
          reject(err);
        }
      } else {
        reject(new Error(xhr.responseText || `Upload failed with status ${xhr.status}`));
      }
    };

    xhr.onerror = () => reject(new Error("Network error during upload."));

    const formData = new FormData();
    formData.append("file", file);
    formData.append("patient_anonymized_id", patientAnonymizedId);
    formData.append("frame_step", String(frameStep));
    if (pixelSpacingMm !== null && !Number.isNaN(pixelSpacingMm) && pixelSpacingMm > 0) {
      formData.append("pixel_spacing_mm", String(pixelSpacingMm));
    }

    xhr.send(formData);
  });
}
