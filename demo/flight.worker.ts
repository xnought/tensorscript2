import { sampleShard, type Request } from "../src/flight/parallel.js";

self.onmessage = ({ data }: MessageEvent<Request>) => {
  const batch = sampleShard(data);
  self.postMessage(batch, { transfer: batch.mass.map((row) => row.buffer) });
};
