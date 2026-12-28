import React from "react";
import { IconAlertTriangle } from "./Icons";

export const ComplianceView: React.FC = () => (
  <div className="compliance-view-container">
    <div className="card compliance-hero-card">
      <div className="hero-left">
        <div className="hero-icon-box">
          <IconAlertTriangle size={28} className="amber" />
        </div>
        <div>
          <div className="hero-tag-row">
            <span className="active-status-badge">RESEARCH SOFTWARE — NOT CERTIFIED</span>
          </div>
          <h2 className="hero-model-title">Safety and validation status</h2>
          <p className="hero-description">
            This project has not demonstrated regulatory clearance, clinical validation,
            or compliance with the standards listed below.
          </p>
        </div>
      </div>
    </div>

    <div className="card">
      <h3 className="card-title">Known limitations</h3>
      <ul>
        <li>Model evaluation artifacts report poor segmentation and plane-classification results.</li>
        <li>Independent clinical validation and risk-management evidence are not established here.</li>
        <li>Authentication, access control, encryption, and retention require deployment review.</li>
        <li>Outputs are technical research results and must not be used as a diagnosis.</li>
      </ul>
    </div>
  </div>
);
