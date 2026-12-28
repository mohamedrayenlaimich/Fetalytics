import React from "react";
import { DatasetRecord } from "../types/api";

interface DatasetExplorerProps {
  datasets: DatasetRecord[];
}

export const DatasetExplorer: React.FC<DatasetExplorerProps> = ({ datasets }) => (
  <div className="dataset-view-container">
    <div className="card history-card">
      <div className="card-header">
        <div className="card-title-group">
          <h2 className="card-title">Registered datasets</h2>
        </div>
      </div>
      {datasets.length === 0 ? (
        <p role="status">No datasets were returned by the API.</p>
      ) : (
        <div className="table-responsive">
          <table className="clinical-data-table">
            <thead>
              <tr>
                <th>Name</th>
                <th>Version</th>
                <th>Status</th>
                <th>Storage</th>
                <th>Files</th>
                <th>Split summary</th>
                <th>Created</th>
              </tr>
            </thead>
            <tbody>
              {datasets.map((dataset) => (
                <tr key={dataset.id}>
                  <td>{dataset.name}</td>
                  <td>{dataset.version}</td>
                  <td>{dataset.status}</td>
                  <td>{[dataset.b2_bucket, dataset.b2_prefix].filter(Boolean).join("/") || "Not reported"}</td>
                  <td>{dataset.total_files}</td>
                  <td>{JSON.stringify(dataset.split_summary)}</td>
                  <td>{dataset.created_at.slice(0, 10)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="clinical-limitations-box">
        Dataset registry entries do not by themselves verify annotation quality, split
        integrity, or authorization to use the data.
      </p>
    </div>
  </div>
);
