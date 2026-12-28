import React, { useState } from "react";
import {
  IconUltrasound,
  IconClock,
  IconCheckCircle,
  IconAlertOctagon,
  IconChevronRight,
} from "./Icons";
import { AnalysisJobRecord } from "../types/api";

interface JobQueueProps {
  jobs: AnalysisJobRecord[];
  selectedJobId: number | null;
  onSelectJob: (jobId: number) => void;
}

export const JobQueue: React.FC<JobQueueProps> = ({
  jobs,
  selectedJobId,
  onSelectJob,
}) => {
  const [filter, setFilter] = useState<"all" | "completed" | "processing" | "failed">(
    "all"
  );
  const [searchQuery, setSearchQuery] = useState<string>("");

  const filteredJobs = jobs.filter((j) => {
    if (filter === "completed" && j.status !== "completed") return false;
    if (
      filter === "processing" &&
      !["queued", "processing"].includes(j.status)
    )
      return false;
    if (filter === "failed" && j.status !== "failed") return false;

    if (searchQuery.trim() !== "") {
      const q = searchQuery.toLowerCase();
      const matchFile = j.source_filename.toLowerCase().includes(q);
      const matchId = String(j.id).includes(q);
      const matchType = j.job_type.toLowerCase().includes(q);
      return matchFile || matchId || matchType;
    }
    return true;
  });

  const getStatusIcon = (status: AnalysisJobRecord["status"]) => {
    switch (status) {
      case "completed":
        return <IconCheckCircle size={14} className="status-ico completed" />;
      case "processing":
      case "queued":
        return <IconClock size={14} className="status-ico processing spin-slow" />;
      case "failed":
        return <IconAlertOctagon size={14} className="status-ico failed" />;
    }
  };

  const formatTimestamp = (isoString: string) => {
    try {
      const d = new Date(isoString);
      return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    } catch {
      return isoString;
    }
  };

  return (
    <div className="card job-queue-card">
      <div className="card-header">
        <div className="card-title-group">
          <IconUltrasound size={18} className="card-icon cyan" />
          <h2 className="card-title">Analysis Queue & Sessions</h2>
        </div>
        <span className="badge-count">{jobs.length} Jobs</span>
      </div>

      <div className="queue-controls">
        <input
          type="text"
          className="queue-search-input"
          placeholder="Filter by filename or ID..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
        />
        <div className="queue-filter-tabs">
          <button
            className={`filter-chip ${filter === "all" ? "active" : ""}`}
            onClick={() => setFilter("all")}
          >
            All ({jobs.length})
          </button>
          <button
            className={`filter-chip ${filter === "completed" ? "active" : ""}`}
            onClick={() => setFilter("completed")}
          >
            Done ({jobs.filter((j) => j.status === "completed").length})
          </button>
          <button
            className={`filter-chip ${filter === "processing" ? "active" : ""}`}
            onClick={() => setFilter("processing")}
          >
            Active ({jobs.filter((j) => ["queued", "processing"].includes(j.status)).length})
          </button>
        </div>
      </div>

      <div className="queue-scroll-area">
        {filteredJobs.length === 0 ? (
          <div className="queue-empty-state">
            <p>No scans match the current filter.</p>
          </div>
        ) : (
          filteredJobs.map((job) => {
            const isSelected = selectedJobId === job.id;
            return (
              <div
                key={job.id}
                className={`queue-item ${isSelected ? "selected" : ""} ${job.status}`}
                onClick={() => onSelectJob(job.id)}
              >
                <div className="item-main">
                  <div className="item-title-row">
                    <span className="job-id-pill">#{job.id}</span>
                    <span className="item-filename" title={job.source_filename}>
                      {job.source_filename}
                    </span>
                  </div>

                  <div className="item-meta-row">
                    <span className="item-badge">
                      {job.job_type === "video_analysis" ? "Video analysis" : "Image analysis"}
                    </span>
                    <span className="item-badge-calib">
                      {job.is_calibrated ? `${job.pixel_spacing_mm} mm/px` : "Pixels"}
                    </span>
                    <span className="item-time">
                      {formatTimestamp(job.created_at)}
                    </span>
                  </div>
                </div>

                <div className="item-status-col">
                  <div className={`status-tag ${job.status}`}>
                    {getStatusIcon(job.status)}
                    <span>{job.status}</span>
                  </div>
                  {job.progress_percent < 100 && job.status === "processing" && (
                    <span className="progress-micro">{job.progress_percent}%</span>
                  )}
                  <IconChevronRight size={14} className="chevron-indicator" />
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};

