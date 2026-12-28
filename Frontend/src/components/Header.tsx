import React from "react";
import {
  IconUltrasound,
  IconBrain,
  IconShieldCheck,
  IconDatabase,
  IconRefresh,
  IconActivity,
  IconFileCode,
} from "./Icons";
import { ModelVersionRecord } from "../types/api";

export type ActiveTab = "diagnostic" | "models" | "datasets" | "compliance";

interface HeaderProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  activeModel: ModelVersionRecord | null;
  onRefresh: () => void;
  isRefreshing?: boolean;
}

export const Header: React.FC<HeaderProps> = ({
  activeTab,
  onTabChange,
  activeModel,
  onRefresh,
  isRefreshing = false,
}) => {
  return (
    <header className="clinical-header">
      <div className="header-top-row">
        <div className="brand-lockup">
          <div className="brand-logo-container">
            <IconUltrasound size={26} className="brand-icon" />
            <span className="live-pulse-dot" title="Research application" />
          </div>
          <div className="brand-text">
            <div className="brand-title-wrap">
              <h1 className="brand-title">FETALYTICS</h1>
            <span className="platform-tag">RESEARCH SOFTWARE</span>
            </div>
            <p className="brand-subtitle">
              Ultrasound analysis research platform
            </p>
          </div>
        </div>

        <div className="header-status-group">
          <div className="status-pill status-model">
            <IconBrain size={14} />
            <span className="status-label">Model:</span>
            <span className="status-value highlight-cyan">
              {activeModel ? activeModel.version_tag : "No model registered"}
            </span>
            {activeModel?.evaluation_summary?.segmentation && (
              <span className="status-badge-inline" title="Fetal-head Dice value reported by model registry">
                Reported Dice {(activeModel.evaluation_summary.segmentation.fetal_head_dice_mean * 100).toFixed(1)}%
              </span>
            )}
          </div>

          <div className="status-pill status-backend">
            <span className="indicator-led" />
            <span className="status-label">Engine:</span>
            <span className="status-value">Connection status shown above</span>
          </div>

          <button
            className="refresh-btn"
            onClick={onRefresh}
            disabled={isRefreshing}
            title="Refresh scan queue and telemetry"
          >
            <IconRefresh size={15} className={isRefreshing ? "spin-animation" : ""} />
            <span>Sync</span>
          </button>
        </div>
      </div>

      <div className="header-bottom-row">
        <nav className="clinical-nav" aria-label="Main Navigation">
          <button
            className={`nav-tab ${activeTab === "diagnostic" ? "active" : ""}`}
            onClick={() => onTabChange("diagnostic")}
          >
            <IconUltrasound size={16} />
            <span>Analysis workspace</span>
          </button>

          <button
            className={`nav-tab ${activeTab === "models" ? "active" : ""}`}
            onClick={() => onTabChange("models")}
          >
            <IconActivity size={16} />
            <span>Model Registry & Benchmarks</span>
          </button>

          <button
            className={`nav-tab ${activeTab === "datasets" ? "active" : ""}`}
            onClick={() => onTabChange("datasets")}
          >
            <IconDatabase size={16} />
            <span>Dataset Registry</span>
          </button>

          <button
            className={`nav-tab ${activeTab === "compliance" ? "active" : ""}`}
            onClick={() => onTabChange("compliance")}
          >
            <IconFileCode size={16} />
            <span>Traceability & Audit</span>
          </button>
        </nav>

        <div className="clinical-disclaimer-pill" role="alert">
          <IconShieldCheck size={16} className="disclaimer-icon" />
          <div className="disclaimer-text">
            <strong>RESEARCH OUTPUT — NOT A DIAGNOSIS</strong>
            <span>Model results are unvalidated and require independent review.</span>
          </div>
        </div>
      </div>
    </header>
  );
};

