export interface Metrics {
  vegetation: number;
  slope: number;
  rainfall: number;
  elevation: number;
  soil: string;
  boulders: number;
  ruins: number;
  structures: number;
  lat: number;
  lon: number;
}

export interface ShapItem {
  feature?: string;
  name?: string;
  value?: number;
  impact?: number;
  [key: string]: unknown;
}

export interface PredictionResult {
  probability: number;
  riskLabel: "LOW" | "MODERATE" | "HIGH";
  explanation: string;
  insightMode: string;
  insightStatus: string | null;
  metrics: Metrics;
  shap: ShapItem[];
  images: {
    original: string;
    detection: string;
    segmentation: string;
    combined: string;
    heatmap: string;
  };
}
