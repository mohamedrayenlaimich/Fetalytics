import React from "react";
import { IconActivity, IconAlertTriangle, IconBrain, IconCrosshair } from "./Icons";
import { AnalysisJobRecord, MeasurementRecord } from "../types/api";

interface BiometricsCardsProps {
  job: AnalysisJobRecord;
  measurements?: MeasurementRecord[];
}

function findMeasurement(measurements: MeasurementRecord[], token: string) {
  return measurements.find((measurement) =>
    measurement.measurement_type.toUpperCase().includes(token)
  );
}

function MeasurementCard({
  title,
  abbreviation,
  measurement,
  icon,
}: {
  title: string;
  abbreviation: string;
  measurement?: MeasurementRecord;
  icon: React.ReactNode;
}) {
  return (
    <div className="biometric-kpi-card">
      <div className="kpi-header">
        <div className="kpi-title-wrap">
          <span className="kpi-label">{title}</span>
          <span className="kpi-acronym">{abbreviation}</span>
        </div>
        {icon}
      </div>
      <div className="kpi-body">
        {measurement ? (
          <>
            <div className="kpi-value-row">
              <span className="kpi-main-number">
                {(measurement.value_mm ?? measurement.value).toFixed(1)}
              </span>
              <span className="kpi-unit">{measurement.is_calibrated ? "mm" : measurement.unit}</span>
            </div>
            <p className="sub-hint">Reported model output · verify independently</p>
            <div className="kpi-confidence-meter">
              <div className="meter-label-row">
                <span>Model confidence score: {(measurement.confidence_score * 100).toFixed(0)}%</span>
              </div>
              <div className="meter-bar">
                <div className="meter-fill" style={{ width: `${Math.max(0, Math.min(100, measurement.confidence_score * 100))}%` }} />
              </div>
            </div>
          </>
        ) : (
          <p className="muted-text">No {abbreviation} measurement was recorded for this job.</p>
        )}
      </div>
    </div>
  );
}

export const BiometricsCards: React.FC<BiometricsCardsProps> = ({ job, measurements = [] }) => {
  const bpd = findMeasurement(measurements, "BPD");
  const hc = findMeasurement(measurements, "HC");
  const aop = findMeasurement(measurements, "AOP") ?? findMeasurement(measurements, "ANGLE");
  const planeProbability = job.result_summary?.standard_plane_probability;
  const planeFlag = job.result_summary?.is_standard_plane;

  return (
    <div className="biometrics-card-grid">
      <MeasurementCard title="Biparietal Diameter" abbreviation="BPD" measurement={bpd} icon={<IconCrosshair size={18} className="kpi-icon cyan" />} />
      <MeasurementCard title="Head Circumference" abbreviation="HC" measurement={hc} icon={<IconBrain size={18} className="kpi-icon green" />} />
      <MeasurementCard title="Angle of Progression" abbreviation="AoP" measurement={aop} icon={<IconActivity size={18} className="kpi-icon amber" />} />
      <div className="biometric-kpi-card">
        <div className="kpi-header">
          <div className="kpi-title-wrap">
            <span className="kpi-label">Model plane score</span>
            <span className="kpi-acronym">QC</span>
          </div>
          <IconAlertTriangle size={18} className="kpi-icon amber" />
        </div>
        <div className="kpi-body">
          <div className="kpi-value-row">
            <span className="kpi-main-number">
              {planeProbability === undefined ? "—" : `${(planeProbability * 100).toFixed(0)}%`}
            </span>
            <span className="status-badge-inline">
              {planeFlag === undefined ? "Not reported" : planeFlag ? "Model flag: standard" : "Model flag: non-standard"}
            </span>
          </div>
          <p className="sub-hint">
            This score is a model output; it does not verify anatomical landmarks or image suitability.
          </p>
        </div>
      </div>
    </div>
  );
};
