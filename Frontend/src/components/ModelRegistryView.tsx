import React from "react";
import { ModelVersionRecord } from "../types/api";

interface ModelRegistryViewProps {
  models: ModelVersionRecord[];
}

export const ModelRegistryView: React.FC<ModelRegistryViewProps> = ({ models }) => (
  <div className="models-view-container">
    <div className="card history-card">
      <div className="card-header">
        <div className="card-title-group">
          <h2 className="card-title">Registered model versions</h2>
        </div>
      </div>
      {models.length === 0 ? (
        <p role="status">No model versions were returned by the API.</p>
      ) : (
        <div className="table-responsive">
          <table className="clinical-data-table">
            <thead>
              <tr>
                <th>Version</th>
                <th>Task</th>
                <th>Architecture</th>
                <th>Dataset</th>
                <th>Status</th>
                <th>Evaluation summary</th>
                <th>Limitations</th>
              </tr>
            </thead>
            <tbody>
              {models.map((model) => (
                <tr key={model.id}>
                  <td>{model.version_tag}</td>
                  <td>{model.task_name}</td>
                  <td>{model.architecture}</td>
                  <td>{model.dataset_version}</td>
                  <td>{model.is_active ? "Active in registry" : "Inactive"}</td>
                  <td>
                    {model.evaluation_summary
                      ? JSON.stringify(model.evaluation_summary)
                      : "Not reported"}
                  </td>
                  <td>{model.limitations_notes || "Not provided"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="clinical-limitations-box">
        Registry status and reported metrics do not establish clinical validation or fitness
        for diagnosis.
      </p>
    </div>
  </div>
);
