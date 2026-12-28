import React, { useState, useRef } from "react";
import {
  IconUploadCloud,
  IconSliders,
  IconSparkles,
  IconCheckCircle,
  IconX,
} from "./Icons";

interface UploadSectionProps {
  onAnalyzeSubmit: (params: {
    file: File;
    subjectId: string;
    pixelSpacingMm: number | null;
    frameStep: number;
  }) => Promise<void>;
  isSubmitting: boolean;
  uploadPercent: number;
}

const CALIBRATION_PRESETS = [
  { label: "Uncalibrated (Pixels only)", value: null },
  { label: "Custom Pixel Spacing...", value: "custom" },
];

export const UploadSection: React.FC<UploadSectionProps> = ({
  onAnalyzeSubmit,
  isSubmitting,
  uploadPercent,
}) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const [subjectId, setSubjectId] = useState<string>(
    () => `SUBJ-${crypto.randomUUID().slice(0, 8).toUpperCase()}`
  );
  const [presetIndex, setPresetIndex] = useState<number>(0);
  const [customPixelSpacing, setCustomPixelSpacing] = useState<string>("");
  const [frameStep, setFrameStep] = useState<number>(4);
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleGeneratePseudonym = () => {
    setSubjectId(`SUBJ-${crypto.randomUUID().slice(0, 8).toUpperCase()}`);
  };

  const handleDragEnter = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(false);
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      setSelectedFile(e.dataTransfer.files[0]);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) return;

    let spacing: number | null = null;
    const currentPreset = CALIBRATION_PRESETS[presetIndex];
    if (currentPreset.value === "custom") {
      const parsed = parseFloat(customPixelSpacing);
      spacing = !Number.isNaN(parsed) && parsed > 0 ? parsed : null;
    } else {
      spacing = null;
    }

    await onAnalyzeSubmit({
      file: selectedFile,
      subjectId: subjectId.trim(),
      pixelSpacingMm: spacing,
      frameStep,
    });
  };

  const isVideo = selectedFile
    ? /\.(mp4|avi|mov|mkv)$/i.test(selectedFile.name)
    : false;

  return (
    <div className="card upload-card">
      <div className="card-header">
        <div className="card-title-group">
          <IconUploadCloud size={18} className="card-icon cyan" />
          <h2 className="card-title">Ultrasound Ingestion & Analysis</h2>
        </div>
        <span className="badge-subtle">Image / Video</span>
      </div>

      <form onSubmit={handleSubmit} className="upload-form-v2">
        {/* Dropzone Area */}
        <div
          className={`dropzone ${isDragOver ? "drag-over" : ""} ${
            selectedFile ? "has-file" : ""
          }`}
          onDragEnter={handleDragEnter}
          onDragLeave={handleDragLeave}
          onDragOver={handleDragOver}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
        >
          <input
            type="file"
            ref={fileInputRef}
            style={{ display: "none" }}
            accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff,.webp,.mp4,.avi,.mov"
            onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
          />

          {selectedFile ? (
            <div className="file-preview-strip">
              <div className="file-icon-box">
                <IconCheckCircle size={24} className="file-success-icon" />
              </div>
              <div className="file-details">
                <span className="file-name" title={selectedFile.name}>
                  {selectedFile.name}
                </span>
                <span className="file-meta">
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB ·{" "}
                  {isVideo ? "Video file" : "Image file"}
                </span>
              </div>
              <button
                type="button"
                className="clear-file-btn"
                onClick={(e) => {
                  e.stopPropagation();
                  setSelectedFile(null);
                }}
                title="Remove file"
              >
                <IconX size={16} />
              </button>
            </div>
          ) : (
            <div className="dropzone-content">
              <div className="upload-icon-pulse">
                <IconUploadCloud size={32} />
              </div>
              <div className="dropzone-text">
                <p className="primary-text">
                  Drag and drop ultrasound scan or <strong>browse files</strong>
                </p>
                <p className="secondary-text">
                  Supports PNG, JPEG, TIFF, WebP, MP4, AVI, and MOV files. DICOM is not supported.
                </p>
              </div>
            </div>
          )}
        </div>

        {/* Anonymized Subject ID */}
        <div className="form-field-group">
          <div className="field-label-row">
            <label htmlFor="subject-id-input" className="field-label">
              Research record label
            </label>
            <button
              type="button"
              className="link-btn"
              onClick={handleGeneratePseudonym}
            >
              Generate random label
            </button>
          </div>
          <input
            id="subject-id-input"
            type="text"
            className="text-input"
            value={subjectId}
            onChange={(e) => setSubjectId(e.target.value)}
            placeholder="e.g. study-001"
            required
          />
          <p className="field-hint">
            Use a study code only. This app does not remove identifying image content or metadata.
          </p>
        </div>

        {/* Machine Calibration Presets */}
        <div className="form-field-group">
          <label className="field-label">
            Pixel spacing calibration
          </label>
          <div className="select-wrap">
            <select
              className="select-input"
              value={presetIndex}
              onChange={(e) => setPresetIndex(Number(e.target.value))}
            >
              {CALIBRATION_PRESETS.map((p, idx) => (
                <option key={idx} value={idx}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>

          {CALIBRATION_PRESETS[presetIndex].value === "custom" && (
            <div className="custom-spacing-input-wrap">
              <input
                type="number"
                step="0.001"
                min="0.01"
                max="1.5"
                required
                className="text-input"
                placeholder="Enter verified mm/pixel value"
                value={customPixelSpacing}
                onChange={(e) => setCustomPixelSpacing(e.target.value)}
              />
              <span className="unit-label">mm / px</span>
            </div>
          )}
        </div>

        {/* Advanced Video Controls Accordion */}
        {isVideo && (
          <div className="advanced-section">
            <button
              type="button"
              className="advanced-toggle-btn"
              onClick={() => setShowAdvanced(!showAdvanced)}
            >
              <IconSliders size={14} />
              <span>Video Inference Parameters (Frame Step: {frameStep})</span>
            </button>

            {showAdvanced && (
              <div className="advanced-body">
                <div className="slider-row">
                  <div className="slider-label-wrap">
                    <span>Frame Subsampling Rate</span>
                    <span className="slider-value">Every {frameStep} frames</span>
                  </div>
                  <input
                    type="range"
                    min="1"
                    max="15"
                    step="1"
                    value={frameStep}
                    onChange={(e) => setFrameStep(Number(e.target.value))}
                    className="range-slider"
                  />
                  <span className="slider-hint">
                    Lower step increases temporal granularity; higher step accelerates inference.
                  </span>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Upload Progress Bar */}
        {isSubmitting && (
          <div className="upload-progress-card">
            <div className="progress-info-row">
              <span className="progress-title">
                {uploadPercent < 100
                  ? "Uploading scan..."
                  : "Creating analysis job..."}
              </span>
              <span className="progress-pct">{uploadPercent}%</span>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill-glow"
                style={{ width: `${uploadPercent}%` }}
              />
            </div>
          </div>
        )}

        {/* Submit Button */}
        <button
          type="submit"
          className="submit-analyze-btn"
          disabled={!selectedFile || isSubmitting}
        >
          <IconSparkles size={18} />
          <span>
            {isSubmitting ? "Processing research analysis…" : "Start research analysis"}
          </span>
        </button>
      </form>
    </div>
  );
};

