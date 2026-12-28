import React, { useState } from "react";
import {
  IconFileCode,
  IconDownload,
  IconCheckCircle,
  IconShieldCheck,
} from "./Icons";
import { MeasurementRecord } from "../types/api";

interface MeasurementsTableProps {
  measurements: MeasurementRecord[];
  jobId: number;
  onDownloadReport: (jobId: number) => void;
  disclaimer: string;
}

export const MeasurementsTable: React.FC<MeasurementsTableProps> = ({
  measurements,
  jobId,
  onDownloadReport,
  disclaimer,
}) => {
  const [copied, setCopied] = useState<boolean>(false);

  const handleCopySummary = () => {
    const lines = [
      `FETALYTICS RESEARCH OUTPUT — JOB #${jobId}`,
      "---------------------------------------------",
      ...measurements.map(
        (m) =>
          `${m.measurement_type}: ${m.value.toFixed(2)} ${m.unit} (Confidence: ${(
            m.confidence_score * 100
          ).toFixed(1)}%, Uncertainty: ±${
            m.uncertainty_mm !== null ? `${m.uncertainty_mm} mm` : `${m.uncertainty_px} px`
          })`
      ),
      "---------------------------------------------",
      disclaimer,
    ];
    navigator.clipboard.writeText(lines.join("\n"));
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="card table-card">
      <div className="table-card-header">
        <div className="table-title-group">
          <IconFileCode size={18} className="card-icon cyan" />
          <div>
            <h3 className="table-title">Measurements returned by the model</h3>
            <span className="table-subtitle">
              Values and method metadata are shown as returned; they are not clinically validated.
            </span>
          </div>
        </div>

        <div className="table-actions-group">
          <button
            className="secondary-action-btn"
            onClick={handleCopySummary}
            title="Copy summary to clipboard"
          >
            {copied ? <IconCheckCircle size={14} className="green" /> : null}
            <span>{copied ? "Copied" : "Copy measurements"}</span>
          </button>

          <button
            className="primary-action-btn"
            onClick={() => onDownloadReport(jobId)}
          >
            <IconDownload size={14} />
            <span>Export analysis JSON</span>
          </button>
        </div>
      </div>

      <div className="table-responsive-wrapper">
        <table className="clinical-data-table">
          <thead>
            <tr>
              <th>Biometric Metric</th>
              <th>Calibrated (mm)</th>
              <th>Raw (px)</th>
              <th>Transducer Pitch</th>
              <th>Spatial Uncertainty</th>
              <th>Model score (uncalibrated)</th>
              <th>Algorithm / Method</th>
              <th>Model Tag</th>
            </tr>
          </thead>
          <tbody>
            {measurements.length === 0 ? (
              <tr>
                <td colSpan={8} className="empty-cell">
                  No automated biometric measurements recorded for this scan.
                </td>
              </tr>
            ) : (
              measurements.map((m) => (
                <tr key={m.id}>
                  <td className="metric-name-cell">
                    <strong>{m.measurement_type}</strong>
                    {m.estimated_ga_weeks && (
                      <span className="ga-pill">
                        {m.estimated_ga_weeks.toFixed(1)}w GA
                      </span>
                    )}
                  </td>
                  <td className="value-cell highlight">
                    {m.value_mm !== null ? (
                      <strong>{m.value_mm.toFixed(2)} mm</strong>
                    ) : (
                      <span className="muted-text">Uncalibrated</span>
                    )}
                  </td>
                  <td className="value-cell mono">
                    {m.value_px.toFixed(1)} px
                  </td>
                  <td className="mono-cell">
                    {m.is_calibrated && m.pixel_spacing_mm
                      ? `${m.pixel_spacing_mm} mm/px`
                      : "Uncalibrated"}
                  </td>
                  <td className="uncertainty-cell">
                    ±{m.uncertainty_mm !== null ? `${m.uncertainty_mm} mm` : `${m.uncertainty_px} px`}
                  </td>
                  <td className="confidence-cell">
                    <div className="inline-conf-wrap">
                      <span className="conf-pct">
                        {(m.confidence_score * 100).toFixed(1)}%
                      </span>
                      <div className="conf-bar-mini">
                        <div
                          className="conf-bar-fill"
                          style={{
                            width: `${m.confidence_score * 100}%`,
                            backgroundColor: "#06b6d4",
                          }}
                        />
                      </div>
                    </div>
                  </td>
                  <td className="method-cell">
                    <code>{m.method}</code>
                  </td>
                  <td className="version-cell">
                    <span className="version-badge-micro">
                      {m.model_version_tag || "Not recorded"}
                    </span>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      <div className="table-disclaimer-strip">
        <IconShieldCheck size={16} className="disclaimer-strip-icon" />
        <p className="disclaimer-strip-text">
          {disclaimer ||
            "Research output only. These values are not a diagnosis and have not been shown to be clinically reliable."}
        </p>
      </div>
    </div>
  );
};

