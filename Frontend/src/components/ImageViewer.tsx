import React, { useEffect, useState } from "react";
import {
  IconEye,
  IconMaximize,
  IconLayers,
  IconCheckCircle,
  IconCrosshair,
  IconAlertTriangle,
  IconX,
} from "./Icons";
import { AnalysisJobRecord } from "../types/api";
import { fetchJobMedia } from "../services/api";

interface ImageViewerProps {
  job: AnalysisJobRecord;
}

type ViewMode = "split" | "side_by_side" | "annotated" | "original";

export const ImageViewer: React.FC<ImageViewerProps> = ({ job }) => {
  const [mediaUrls, setMediaUrls] = useState<{ original?: string; annotated?: string } | null>(null);
  const [mediaErrors, setMediaErrors] = useState<{ original?: string; annotated?: string }>({});
  const [viewMode, setViewMode] = useState<ViewMode>("side_by_side");
  const [sliderPosition, setSliderPosition] = useState<number>(50);
  const [isHighContrast, setIsHighContrast] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  const isVideo = job.job_type === "video_analysis";
  const originalUrl = mediaUrls?.original ?? "";
  const annotatedUrl = mediaUrls?.annotated ?? "";

  useEffect(() => {
    let cancelled = false;
    let createdUrls: string[] = [];
    setMediaUrls(null);
    setMediaErrors({});
    Promise.allSettled([
      fetchJobMedia(job.id, "original"),
      fetchJobMedia(job.id, "keyframe"),
    ]).then(([original, annotated]) => {
      if (cancelled) return;
      const urls: { original?: string; annotated?: string } = {};
      const errors: { original?: string; annotated?: string } = {};
      if (original.status === "fulfilled") {
        urls.original = URL.createObjectURL(original.value);
        createdUrls.push(urls.original);
      } else {
        errors.original = original.reason instanceof Error
          ? original.reason.message
          : "Original scan media is unavailable.";
      }
      if (annotated.status === "fulfilled") {
        urls.annotated = URL.createObjectURL(annotated.value);
        createdUrls.push(urls.annotated);
      } else {
        errors.annotated = annotated.reason instanceof Error
          ? annotated.reason.message
          : "Annotated keyframe is unavailable.";
      }
      setMediaUrls(urls);
      setMediaErrors(errors);
    });
    return () => {
      cancelled = true;
      createdUrls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [job.id]);

  const summary = job.result_summary;
  const planeProb = summary?.standard_plane_probability;
  const isPlaneAccepted = summary?.is_standard_plane;

  return (
    <div className={`card viewer-card ${isHighContrast ? "high-contrast" : ""}`}>
      {/* Viewer Header Controls */}
      <div className="viewer-header">
        <div className="viewer-title-group">
          <IconEye size={18} className="card-icon cyan" />
          <div>
            <h3 className="viewer-title">Ultrasound analysis viewer</h3>
            <span className="viewer-meta">
              Job #{job.id} · {job.source_filename} · {job.is_calibrated ? `${job.pixel_spacing_mm} mm/px` : "Uncalibrated (px)"}
            </span>
          </div>
        </div>

        <div className="viewer-actions">
          {/* Mode Selector */}
          <div className="view-mode-pill-group">
            <button
              className={`mode-btn ${viewMode === "side_by_side" ? "active" : ""}`}
              onClick={() => setViewMode("side_by_side")}
              title="Side by side comparison"
            >
              Side-by-Side
            </button>
            <button
              className={`mode-btn ${viewMode === "split" ? "active" : ""}`}
              onClick={() => setViewMode("split")}
              title="Interactive curtain wipe"
            >
              Curtain Wipe
            </button>
            <button
              className={`mode-btn ${viewMode === "annotated" ? "active" : ""}`}
              onClick={() => setViewMode("annotated")}
              title="Annotated keyframe only"
            >
              AI Keyframe
            </button>
            <button
              className={`mode-btn ${viewMode === "original" ? "active" : ""}`}
              onClick={() => setViewMode("original")}
              title="Raw ultrasound only"
            >
              Raw Input
            </button>
          </div>

          {/* High Contrast Toggle */}
          <button
            className={`tool-icon-btn ${isHighContrast ? "active" : ""}`}
            onClick={() => setIsHighContrast(!isHighContrast)}
            title="High contrast enhancement for clinical viewing rooms"
          >
            <IconLayers size={16} />
          </button>

          {/* Fullscreen Modal Toggle */}
          <button
            className="tool-icon-btn"
            onClick={() => setIsFullscreen(true)}
            title="Expand to Fullscreen Diagnostic Lightbox"
          >
            <IconMaximize size={16} />
          </button>
        </div>
      </div>

      {/* Non-Standard Plane Clinical Warning Ribbon */}
      {isPlaneAccepted === false && planeProb !== undefined && (
        <div className="non-standard-plane-ribbon">
          <IconAlertTriangle size={16} className="ribbon-icon" />
          <div className="ribbon-content">
            <strong>Model returned a non-standard plane flag ({(planeProb * 100).toFixed(0)} score):</strong>
            <span> This model output does not identify a specific anatomical view or provide a diagnosis.</span>
          </div>
        </div>
      )}

      {/* Main Image Stage */}
      <div className="viewer-stage">
        {!mediaUrls && <p role="status">Loading scan media…</p>}
        {mediaUrls && <>
        {viewMode === "side_by_side" && (
          <div className="stage-side-by-side">
            <div className="stage-pane original-pane">
              <div className="pane-header">
                <span className="pane-label">Raw Ultrasound Input</span>
                <span className="pane-tag">
                  {isVideo ? "Source Video Stream" : "Source B-Mode Frame"}
                </span>
              </div>
              <div className="media-container">
                {!originalUrl && <p role="alert">{mediaErrors.original}</p>}
                {isVideo ? (
                  originalUrl && <video src={originalUrl} controls muted className="stage-media" />
                ) : (
                  originalUrl && <img src={originalUrl} alt="Raw Ultrasound" className="stage-media" />
                )}
              </div>
            </div>

            <div className="stage-pane annotated-pane">
              <div className="pane-header">
                <span className="pane-label">Analysis output</span>
                <span className={`pane-tag ${isPlaneAccepted === true ? "cyan" : "warn"}`}>
                  {isPlaneAccepted === undefined ? "Plane QC unavailable" : isPlaneAccepted ? "Plane marked standard" : "Plane marked non-standard"}
                </span>
              </div>
              <div className="media-container">
                {annotatedUrl ? (
                  <img src={annotatedUrl} alt="Annotated analysis output" className="stage-media" />
                ) : (
                  <p role="status">Annotated keyframe unavailable for this job. {mediaErrors.annotated}</p>
                )}
                {/* HUD Overlay Badge */}
                <div className="stage-hud-watermark">
                  <div className="hud-line">
                    <span className="hud-label">PLANE QC:</span>
                    <span className={`hud-val ${isPlaneAccepted === true ? "ok" : "warn"}`}>
                      {planeProb === undefined ? "Not reported" : `${(planeProb * 100).toFixed(0)}%`}
                    </span>
                  </div>
                  {isPlaneAccepted === false && (
                    <div className="hud-line">
                      <span className="hud-label">VIEW:</span>
                      <span className="hud-val warn">NON-STANDARD</span>
                    </div>
                  )}
                  <div className="hud-line">
                    <span className="hud-label">CALIB:</span>
                    <span className="hud-val">
                      {job.is_calibrated ? `${job.pixel_spacing_mm} mm/px` : "UNCALIBRATED"}
                    </span>
                  </div>
                  <div className="hud-disclaimer">DECISION-SUPPORT ONLY</div>
                </div>
              </div>
            </div>
          </div>
        )}

        {viewMode === "split" && annotatedUrl && originalUrl && (
          <div className="stage-split-curtain">
            <div className="split-wrapper">
              <img
                src={annotatedUrl}
                alt="AI Annotated Overlay"
                className="split-annotated"
              />
              <div
                className="split-revealer"
                style={{ clipPath: `inset(0 ${100 - sliderPosition}% 0 0)` }}
              >
                <img
                  src={originalUrl}
                  alt="Raw Ultrasound Underlay"
                  className="split-original"
                />
              </div>
              <div
                className="split-handle"
                style={{ left: `${sliderPosition}%` }}
              >
                <div className="split-handle-line" />
                <div className="split-handle-badge">◀ RAW | AI ▶</div>
              </div>
            </div>
            <div className="split-slider-control-bar">
              <span className="slider-label-left">Raw Scan</span>
              <input
                type="range"
                min="0"
                max="100"
                value={sliderPosition}
                onChange={(e) => setSliderPosition(Number(e.target.value))}
                className="curtain-slider"
              />
              <span className="slider-label-right">AI Overlay</span>
            </div>
          </div>
        )}

        {viewMode === "split" && (!annotatedUrl || !originalUrl) && (
          <div className="stage-focus">
            <p role="status">Comparison view unavailable because required media is missing.</p>
            {originalUrl && (isVideo
              ? <video src={originalUrl} controls muted className="stage-media focus-media" />
              : <img src={originalUrl} alt="Raw Ultrasound" className="stage-media focus-media" />)}
          </div>
        )}

        {viewMode === "annotated" && (
          <div className="stage-focus">
            <div className="media-container focus-container">
              {annotatedUrl
                ? <img src={annotatedUrl} alt="Annotated analysis output" className="stage-media focus-media" />
                : <p role="status">Annotated keyframe unavailable for this job. {mediaErrors.annotated}</p>}
              <div className="stage-hud-watermark">
                <div className="hud-line">
                  <span className="hud-label">PLANE QC:</span>
                  <span className={`hud-val ${isPlaneAccepted === true ? "ok" : "warn"}`}>
                    {planeProb === undefined ? "Not reported" : `${(planeProb * 100).toFixed(0)}%`}
                  </span>
                </div>
                <div className="hud-disclaimer">DECISION-SUPPORT ONLY</div>
              </div>
            </div>
          </div>
        )}

        {viewMode === "original" && (
          <div className="stage-focus">
            <div className="media-container focus-container">
              {!originalUrl ? <p role="alert">{mediaErrors.original}</p> : isVideo ? (
                <video src={originalUrl} controls muted className="stage-media focus-media" />
              ) : (
                <img
                  src={originalUrl}
                  alt="Raw Ultrasound"
                  className="stage-media focus-media"
                />
              )}
            </div>
          </div>
        )}
        </>}
      </div>

      {/* Anatomy & Caliper Legend */}
      <div className="viewer-footer-legend">
        <div className="legend-item">
          <span className="legend-dot cyan" />
          <span className="legend-text">Fetal Cranium Contour (U-Net)</span>
        </div>
        <div className="legend-item">
          <span className="legend-dot green-dashed" />
          <span className="legend-text">Fitted Ellipse (Ramanujan HC)</span>
        </div>
        <div className="legend-item">
          <span className="legend-dot amber" />
          <span className="legend-text">Pubic Symphysis Landmark (AoP)</span>
        </div>
        <div className="legend-item">
          <span className="legend-dot magenta" />
          <span className="legend-text">Biparietal Caliper Axis (BPD)</span>
        </div>
      </div>

      {/* Fullscreen Lightbox Modal */}
      {isFullscreen && (
        <div className="lightbox-overlay" onClick={() => setIsFullscreen(false)}>
          <div
            className="lightbox-dialog"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="lightbox-header">
              <div className="lightbox-title-group">
                <IconCrosshair size={20} className="cyan" />
                <h4>Scan review — Job #{job.id}</h4>
              </div>
              <button
                className="lightbox-close-btn"
                onClick={() => setIsFullscreen(false)}
              >
                <IconX size={20} />
              </button>
            </div>
            <div className="lightbox-content">
              {annotatedUrl
                ? <img src={annotatedUrl} alt="Enlarged annotated scan" className="lightbox-image" />
                : <p role="status">Annotated keyframe unavailable for this job.</p>}
            </div>
            <div className="lightbox-footer">
              <span>Source: {job.source_filename} · Calibration: {job.pixel_spacing_mm ?? "N/A"} mm/px</span>
              <span className="regulatory-tag">Research output — not clinically validated</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
