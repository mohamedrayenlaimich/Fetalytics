import React from "react";
import { IconAlertTriangle, IconInfo } from "./Icons";

interface QualityWarningsProps {
  warnings: string[];
  overallConfidence?: number;
  isCalibrated: boolean;
  planeProbability?: number;
  isStandardPlane?: boolean;
}

export const QualityWarnings: React.FC<QualityWarningsProps> = ({
  warnings,
  overallConfidence,
  isCalibrated,
  planeProbability,
  isStandardPlane,
}) => {
  const hasWarnings = warnings.length > 0;
  const showSection = hasWarnings || !isCalibrated || overallConfidence !== undefined || planeProbability !== undefined;
  if (!showSection) return null;

  return (
    <div className="warnings-container">
      {isStandardPlane === false && (
        <div className="alert-banner warning">
          <IconAlertTriangle size={18} className="alert-banner-icon" />
          <div className="alert-banner-content">
            <strong>The model returned a non-standard plane flag.</strong>
            <p>This model flag does not identify a specific view or confirm the presence or absence of anatomical landmarks.</p>
          </div>
        </div>
      )}

      {overallConfidence !== undefined && (
        <div className="alert-banner info">
          <IconInfo size={18} className="alert-banner-icon" />
          <div className="alert-banner-content">
            <strong>Model confidence score: {(overallConfidence * 100).toFixed(1)}%</strong>
            <p>This score is not a validated probability of correctness.</p>
          </div>
        </div>
      )}

      {!isCalibrated && (
        <div className="alert-banner info">
          <IconInfo size={18} className="alert-banner-icon" />
          <div className="alert-banner-content">
            <strong>Uncalibrated scan — measurements remain in pixel units.</strong>
            <p>No verified pixel spacing was supplied for this scan.</p>
          </div>
        </div>
      )}

      {hasWarnings && (
        <div className="quality-warnings-card">
          <div className="warnings-card-header">
            <IconAlertTriangle size={16} className="amber" />
            <h4 className="warnings-card-title">Model and processing warnings</h4>
          </div>
          <ul className="warnings-list">
            {warnings.map((warning, index) => <li key={index} className="warning-list-item">{warning}</li>)}
          </ul>
        </div>
      )}
    </div>
  );
};
