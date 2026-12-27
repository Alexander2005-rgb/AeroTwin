const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  baseUrl: API_BASE,
  health: () => request("/api/health"),
  hardware: () => request("/api/hardware"),
  materials: () => request("/api/materials"),
  listSimulations: () => request("/api/simulations"),
  createSyntheticGeometry: (payload) =>
    request("/api/geometry/synthetic", { method: "POST", body: JSON.stringify(payload) }),
  uploadGeometry: async (file) => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(`${API_BASE}/api/geometry/upload`, { method: "POST", body: fd });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },
  createSimulation: (payload) =>
    request("/api/simulations", { method: "POST", body: JSON.stringify(payload) }),
  startTraining: (simulationId) =>
    request("/api/training/start", {
      method: "POST",
      body: JSON.stringify({ simulation_id: simulationId }),
    }),
  trainingStatus: (jobId) => request(`/api/training/${jobId}/status`),
  getSimulationField: (simulationId) => request(`/api/simulations/${simulationId}/field?limit=50000`),
  ingestSensors: (payload) =>
    request("/api/sensors/ingest", { method: "POST", body: JSON.stringify(payload) }),
  monitorSensors: (simulationId) => request(`/api/sensors/${simulationId}/monitor`),
  getBenchmarks: () => request("/api/benchmarks"),
  getModels: () => request("/api/models"),
};
