// Compare artifacts only. The benchmark owns measurement and oracle checks.
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";

const { positionals } = parseArgs({ allowPositionals: true });
if (positionals.length !== 3) throw Error("Usage: node gate.mjs goal.json baseline.json candidate.json");
const [goal, base, trial] = positionals.map((path) => JSON.parse(readFileSync(path, "utf8")));
const { metric, direction, minSpeedup, min = {}, max = {} } = goal;
for (const key of Object.keys(goal)) {
  if (!["metric", "direction", "minSpeedup", "min", "max"].includes(key))
    throw Error("Unknown goal field " + key);
}
for (const key of ["workload", "environment"]) {
  if (typeof base[key] !== "string" || !base[key].trim() || trial[key] !== base[key])
    throw Error("Missing or different " + key);
}
if (base.verified !== true || trial.verified !== true) throw Error("Both runs must pass verification");
if (!["lower", "higher"].includes(direction) || typeof metric !== "string" || !metric.trim())
  throw Error("Specify metric and direction (lower or higher)");
if (minSpeedup !== undefined && !(Number.isFinite(minSpeedup) && minSpeedup > 0))
  throw Error("Invalid minSpeedup");
const value = (report, name) => {
  const x = report.metrics?.[name];
  if (!Number.isFinite(x)) throw Error("Missing or invalid metric " + name);
  return x;
};
const before = value(base, metric),
  after = value(trial, metric);
if (before <= 0 || after <= 0) throw Error("Speed metrics must be positive");
const speedup = direction === "lower" ? before / after : after / before;
const failures = [];
if (minSpeedup !== undefined && speedup < minSpeedup) failures.push(`speedup ${speedup} < ${minSpeedup}`);
for (const [limits, lowerBound] of [
  [min, true],
  [max, false],
]) {
  if (!limits || typeof limits !== "object" || Array.isArray(limits)) throw Error("Invalid limits");
  for (const [key, limit] of Object.entries(limits)) {
    if (!Number.isFinite(limit)) throw Error("Invalid limit for " + key);
    const actual = value(trial, key);
    if (lowerBound ? actual < limit : actual > limit)
      failures.push(`${key} ${actual} ${lowerBound ? "<" : ">"} ${limit}`);
  }
}
if (minSpeedup === undefined && !Object.hasOwn(direction === "lower" ? max : min, metric))
  throw Error("Missing speed target");
console.log(JSON.stringify({ metric, before, after, speedup, pass: !failures.length, failures }, null, 2));
if (failures.length) process.exitCode = 1;
