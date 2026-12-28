import React, { useEffect, useState, useCallback } from "react";
import {
  AnalysisJobRecord,
  DatasetRecord,
  MeasurementRecord,
  ModelVersionRecord,
} from "./types/api";
import {
  fetchDatasets,
  fetchJobDetail,
  fetchJobMeasurements,
  fetchJobReport,
  fetchJobs,
  fetchModelVersions,
  setApiKey,
  uploadAndAnalyzeWithProgress,
} from "./services/api";
import { Header, ActiveTab } from "./components/Header";
import { UploadSection } from "./components/UploadSection";
import { JobQueue } from "./components/JobQueue";
import { ImageViewer } from "./components/ImageViewer";
import { BiometricsCards } from "./components/BiometricsCards";
import { MeasurementsTable } from "./components/MeasurementsTable";
import { ReviewerDraftPanel } from "./components/ReviewerDraftPanel";
import { ModelRegistryView } from "./components/ModelRegistryView";
import { DatasetExplorer } from "./components/DatasetExplorer";
import { ComplianceView } from "./components/ComplianceView";
import { QualityWarnings } from "./components/QualityWarnings";
import { CopilotCard } from "./components/CopilotCard";
import { IconAlertTriangle, IconRefresh, IconCheckCircle } from "./components/Icons";
import "./App.css";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("diagnostic");
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [models, setModels] = useState<ModelVersionRecord[]>([]);
  const [jobs, setJobs] = useState<AnalysisJobRecord[]>([]);
  const [selectedJob, setSelectedJob] = useState<AnalysisJobRecord | null>(null);
  const [measurements, setMeasurements] = useState<MeasurementRecord[]>([]);
  const [uploadPercent, setUploadPercent] = useState(0);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [isBackendConnected, setIsBackendConnected] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [apiKeyInput, setApiKeyInput] = useState("");

  const loadOverview = useCallback(async () => {
    setIsRefreshing(true);
    try {
      const [dsList, modelList, jobList] = await Promise.all([
        fetchDatasets(),
        fetchModelVersions(),
        fetchJobs(),
      ]);
      setDatasets(dsList);
      setModels(modelList);
      setJobs(jobList);
      setIsBackendConnected(true);
      setErrorBanner(null);

      const firstJob = jobList[0];
      if (!firstJob) {
        setSelectedJob(null);
        setMeasurements([]);
        return;
      }
      const [detail, jobMeasurements] = await Promise.all([
        fetchJobDetail(firstJob.id),
        fetchJobMeasurements(firstJob.id),
      ]);
      setSelectedJob(detail);
      setMeasurements(jobMeasurements);
    } catch (error) {
      setIsBackendConnected(false);
      setDatasets([]);
      setModels([]);
      setJobs([]);
      setSelectedJob(null);
      setMeasurements([]);
      setErrorBanner(
        error instanceof Error ? error.message : "Unable to connect to the Fetalytics API."
      );
    } finally {
      setIsRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  useEffect(() => {
    if (!selectedJob || !["queued", "processing"].includes(selectedJob.status)) return;
    const timer = window.setInterval(async () => {
      try {
        const updated = await fetchJobDetail(selectedJob.id);
        setSelectedJob(updated);
        if (["completed", "failed"].includes(updated.status)) {
          const [jobList, jobMeasurements] = await Promise.all([
            fetchJobs(),
            fetchJobMeasurements(updated.id),
          ]);
          setJobs(jobList);
          setMeasurements(jobMeasurements);
        }
      } catch {
        // A later poll can recover from a transient network error.
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [selectedJob]);

  const handleSelectJob = async (jobId: number) => {
    try {
      const [detail, jobMeasurements] = await Promise.all([
        fetchJobDetail(jobId),
        fetchJobMeasurements(jobId),
      ]);
      setSelectedJob(detail);
      setMeasurements(jobMeasurements);
      setErrorBanner(null);
    } catch (error) {
      setErrorBanner(error instanceof Error ? error.message : "Unable to load this analysis job.");
    }
  };

  const handleAnalyzeSubmit = async ({
    file,
    subjectId,
    pixelSpacingMm,
    frameStep,
  }: {
    file: File;
    subjectId: string;
    pixelSpacingMm: number | null;
    frameStep: number;
  }) => {
    setErrorBanner(null);
    setIsSubmitting(true);
    setUploadPercent(0);
    try {
      const createdJob = await uploadAndAnalyzeWithProgress(
        file,
        subjectId,
        pixelSpacingMm,
        frameStep,
        setUploadPercent
      );
      const [detail, jobList] = await Promise.all([
        fetchJobDetail(createdJob.id),
        fetchJobs(),
      ]);
      setSelectedJob(detail);
      setJobs(jobList);
      setMeasurements(detail.measurements ?? []);
      setIsBackendConnected(true);
    } catch (error) {
      setErrorBanner(
        error instanceof Error ? error.message : "Scan upload or analysis failed."
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleDownloadReport = async (jobId: number) => {
    try {
      const report = await fetchJobReport(jobId);
      const blob = new Blob([JSON.stringify(report, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `fetalytics_analysis_report_${jobId}.json`;
      link.click();
      URL.revokeObjectURL(url);
    } catch (error) {
      setErrorBanner(error instanceof Error ? error.message : "Report retrieval failed.");
    }
  };

  const handleConnect = async (event: React.FormEvent) => {
    event.preventDefault();
    setApiKey(apiKeyInput);
    await loadOverview();
    setApiKeyInput("");
  };

  const activeModel = models.find((model) => model.is_active) || models[0] || null;

  return (
    <div className="fetalytics-root">
      <Header
        activeTab={activeTab}
        onTabChange={setActiveTab}
        activeModel={activeModel}
        onRefresh={loadOverview}
        isRefreshing={isRefreshing}
      />

      {!isBackendConnected && (
        <div className="offline-notice-bar" role="status">
          <div className="offline-notice-content">
            <span className="notice-dot" />
            <span>
              <strong>API unavailable.</strong> No sample patient or model results are shown.
              Connect with the server API key, or check API availability.
            </span>
          </div>
          <form onSubmit={handleConnect} className="offline-retry-btn">
            <label htmlFor="api-key-input">API key</label>
            <input
              id="api-key-input"
              type="password"
              autoComplete="off"
              value={apiKeyInput}
              onChange={(event) => setApiKeyInput(event.target.value)}
              aria-label="Server API key"
            />
            <button type="submit" disabled={!apiKeyInput.trim() || isRefreshing}>
              <IconRefresh size={13} />
              <span>Connect</span>
            </button>
          </form>
        </div>
      )}

      {errorBanner && (
        <div className="alert-banner error global-alert" role="alert">
          <div className="alert-banner-content">
            <IconAlertTriangle size={18} className="alert-banner-icon" />
            <span>{errorBanner}</span>
          </div>
          <button className="dismiss-btn" onClick={() => setErrorBanner(null)}>
            Dismiss
          </button>
        </div>
      )}

      <main className="clinical-main-content">
        {activeTab === "diagnostic" && (
          <div className="diagnostic-cockpit-grid">
            <aside className="cockpit-sidebar">
              <UploadSection
                onAnalyzeSubmit={handleAnalyzeSubmit}
                isSubmitting={isSubmitting}
                uploadPercent={uploadPercent}
              />
              <JobQueue
                jobs={jobs}
                selectedJobId={selectedJob?.id ?? null}
                onSelectJob={handleSelectJob}
              />
            </aside>

            <section className="cockpit-viewport">
              {selectedJob ? (
                <>
                  <ImageViewer job={selectedJob} />
                  <CopilotCard jobId={selectedJob.id} sourceFilename={selectedJob.source_filename} />
                  <BiometricsCards job={selectedJob} measurements={measurements} />
                  <QualityWarnings
                    warnings={selectedJob.quality_warnings}
                    overallConfidence={selectedJob.result_summary?.overall_confidence}
                    isCalibrated={selectedJob.is_calibrated}
                    planeProbability={selectedJob.result_summary?.standard_plane_probability}
                    isStandardPlane={selectedJob.result_summary?.is_standard_plane}
                  />
                  <MeasurementsTable
                    measurements={measurements}
                    jobId={selectedJob.id}
                    onDownloadReport={handleDownloadReport}
                    disclaimer={selectedJob.disclaimer}
                  />
                  <ReviewerDraftPanel job={selectedJob} measurements={measurements} />
                </>
              ) : (
                <div className="card empty-diagnostic-state">
                  <IconCheckCircle size={40} className="empty-icon" />
                  <h3>No Analysis Selected</h3>
                  <p>Submit a scan for analysis or select a job from the queue.</p>
                </div>
              )}
            </section>
          </div>
        )}
        {activeTab === "models" && <ModelRegistryView models={models} />}
        {activeTab === "datasets" && <DatasetExplorer datasets={datasets} />}
        {activeTab === "compliance" && <ComplianceView />}
      </main>

      <footer className="clinical-footer">
        <div className="footer-left">
          <span className="footer-brand">FETALYTICS RESEARCH</span>
          <span className="footer-meta">
            Model and dataset information is shown only when returned by the configured API.
          </span>
        </div>
        <div className="footer-right">
          <span className="highlight-warning">RESEARCH USE — NOT A DIAGNOSIS</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
