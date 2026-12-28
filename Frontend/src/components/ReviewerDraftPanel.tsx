import React, { useEffect, useState } from "react";
import { AnalysisJobRecord, ClinicalReportRecord, MeasurementRecord } from "../types/api";
import { fetchReviewerReports, saveReviewerDraft } from "../services/api";

interface ReviewerDraftPanelProps {
  job: AnalysisJobRecord;
  measurements: MeasurementRecord[];
}

export const ReviewerDraftPanel: React.FC<ReviewerDraftPanelProps> = ({ job, measurements }) => {
  const [draft, setDraft] = useState<ClinicalReportRecord | null>(null);
  const [findings, setFindings] = useState("");
  const [recommendations, setRecommendations] = useState("");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedMessage, setSavedMessage] = useState<string | null>(null);

  const canSave = job.scan_id !== null && job.session_id != null && job.status === "completed";

  useEffect(() => {
    let cancelled = false;
    setDraft(null);
    setFindings("");
    setRecommendations("");
    setError(null);
    setSavedMessage(null);
    if (!job.session_id) return;

    setLoading(true);
    fetchReviewerReports(job.session_id)
      .then((reports) => {
        if (cancelled) return;
        const latestDraft = reports
          .filter((report) => report.status === "draft")
          .sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at))[0];
        if (latestDraft) {
          setDraft(latestDraft);
          setFindings(latestDraft.clinical_findings ?? "");
          setRecommendations(latestDraft.recommendations ?? "");
        }
      })
      .catch((loadError: unknown) => {
        if (!cancelled) setError(loadError instanceof Error ? loadError.message : "Could not load saved draft.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => { cancelled = true; };
  }, [job.session_id]);

  const handleSave = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!canSave || job.scan_id === null || job.session_id == null) return;
    setSaving(true);
    setError(null);
    setSavedMessage(null);
    try {
      const saved = await saveReviewerDraft(draft?.id ?? null, {
        scan_id: job.scan_id,
        session_id: job.session_id,
        report_title: "Reviewer-entered study impression",
        clinical_findings: findings.trim(),
        recommendations: recommendations.trim(),
        summary_metrics: {
          source: "analysis_job",
          analysis_job_id: job.id,
          model_measurements: measurements,
        },
        status: "draft",
      });
      setDraft(saved);
      setSavedMessage("Draft saved. It remains unsigned.");
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Could not save reviewer draft.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <section className="card reviewer-draft-card">
      <div className="card-header">
        <div className="card-title-group">
          <h3 className="card-title">Reviewer-entered impression</h3>
        </div>
        <span className="badge-subtle">Manual entry · unsigned</span>
      </div>
      <p>
        This impression is entered by the reviewer; the AI does not generate or verify it.
        Reviewer identity and signature are not authenticated by this prototype. Use only
        data approved for research testing.
      </p>
      {!canSave && (
        <p role="status">A completed analysis linked to a scan and analysis session is required to save a draft.</p>
      )}
      {loading && <p role="status">Loading saved draft…</p>}
      <form onSubmit={handleSave}>
        <label className="field-label" htmlFor="reviewer-findings">Impression / findings</label>
        <textarea
          id="reviewer-findings"
          className="text-input reviewer-draft-textarea"
          rows={5}
          value={findings}
          onChange={(event) => setFindings(event.target.value)}
          placeholder="Enter the reviewer’s own interpretation. Do not copy model scores as a diagnosis."
          required
          disabled={!canSave || loading || saving}
        />
        <label className="field-label" htmlFor="reviewer-recommendations">Reviewer notes / plan</label>
        <textarea
          id="reviewer-recommendations"
          className="text-input reviewer-draft-textarea"
          rows={3}
          value={recommendations}
          onChange={(event) => setRecommendations(event.target.value)}
          placeholder="Optional reviewer-entered notes"
          disabled={!canSave || loading || saving}
        />
        <button className="primary-action-btn" type="submit" disabled={!canSave || loading || saving || !findings.trim()}>
          {saving ? "Saving draft…" : draft ? "Update draft" : "Save draft"}
        </button>
      </form>
      {savedMessage && <p role="status">{savedMessage}</p>}
      {error && <p role="alert">{error}</p>}
    </section>
  );
};
