import type { GraphPayload } from "./api";

export function sourceCoverage(data: GraphPayload, internalModules: number) {
  const scope = data.coverage;
  if (!scope) {
    // Older snapshots have no inventory, so their denominator is unknown.
    return { checked: data.statistics?.analyzed_files ?? internalModules, percentage: null };
  }
  const checked = scope.files.filter((file) => file.source && file.analyzed).length;
  const total = scope.source_count;
  if (!total) return { checked: 0, percentage: null };
  const percent = (100 * checked) / total;
  // Avoid rounding very small samples to 0% or incomplete scans to 100%.
  const percentage =
    checked && percent < 0.005
      ? "<0.01%"
      : checked < total && percent >= 99.995
        ? ">99.99%"
        : Number(percent.toFixed(2)) + "%";
  return { checked, percentage };
}
