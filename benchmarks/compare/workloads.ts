// All backends receive the same row-major FP32 inputs. Keep the graphs in one
// place so the comparison can't accidentally omit an activation or residual.
export const shapes = {
  chain: [[1048576], [1048576], [1048576], [1048576]],
  mm512: [
    [512, 512],
    [512, 512],
  ],
  mm1024: [
    [1024, 1024],
    [1024, 1024],
  ],
  sum: [[1024, 1024]],
  softmax: [[1024, 512]],
  mlp: [
    [256, 512],
    [512, 512],
    [512, 256],
  ],
  residualNorm: [[1024, 512], [1024, 512], [512], [512]],
  attention: [
    [256, 512],
    [256, 512],
    [256, 512],
  ],
  ffn: [[256, 512], [512], [512], [512, 2048], [2048, 512]],
  encoder: [
    [256, 512],
    [512],
    [512],
    [512, 512],
    [512, 512],
    [512, 512],
    [512, 512],
    [512],
    [512],
    [512, 2048],
    [2048, 512],
  ],
};
export type Case = keyof typeof shapes;
export const cases = Object.keys(shapes) as Case[];

export interface Ops<T> {
  chain(a: T, b: T, c: T, d: T): T;
  add(a: T, b: T): T;
  mm(a: T, b: T, relu?: boolean): T;
  sum(x: T): T;
  softmax(x: T): T;
  norm(x: T, w: T, b: T): T;
  attention(q: T, k: T, v: T): T;
}
export function forward<T>(name: Case, op: Ops<T>, inputs: T[]): T {
  const [x, a, b, c, d, e, f, g, h, i, j] = inputs as [T, T, T, T, T, T, T, T, T, T, T];
  const ff = (r: T, w: T, bias: T, up: T, down: T) =>
    op.add(r, op.mm(op.mm(op.norm(r, w, bias), up, true), down));
  switch (name) {
    case "chain":
      return op.chain(x, a, b, c);
    case "mm512":
    case "mm1024":
      return op.mm(x, a);
    case "sum":
      return op.sum(x);
    case "softmax":
      return op.softmax(x);
    case "mlp":
      return op.mm(op.mm(x, a, true), b);
    case "residualNorm":
      return op.norm(op.add(x, a), b, c);
    case "attention":
      return op.attention(x, a, b);
    case "ffn":
      return ff(x, a, b, c, d);
    case "encoder": {
      const z = op.norm(x, a, b);
      const mix = op.attention(op.mm(z, c), op.mm(z, d), op.mm(z, e));
      return ff(op.add(x, op.mm(mix, f)), g, h, i, j);
    }
  }
}

export function fixture(name: Case) {
  let seed = 123456789;
  return shapes[name].map((shape, index) => {
    const weight = index > 0 && shape.length === 2 && name !== "attention" && name !== "residualNorm";
    const scale = weight ? Math.sqrt(3 / shape[0]!) : 1;
    const data = Float32Array.from({ length: shape.reduce((a, b) => a * b, 1) }, () => {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      return (seed / 2147483648 - 1) * scale;
    });
    return { shape, data };
  });
}

// Independent scalar oracle, Float64 accumulation throughout.
interface Matrix {
  data: Float64Array;
  cols: number;
}
function matrix(size: number, cols: number) {
  return { data: new Float64Array(size), cols };
}
const cpu: Ops<Matrix> = {
  chain: (x, a, b, c) => ({
    cols: x.cols,
    data: x.data.map((v, i) => Math.max(0, v * a.data[i]! + b.data[i]! - c.data[i]!)),
  }),
  add: (x, y) => ({ cols: x.cols, data: x.data.map((v, i) => v + y.data[i]!) }),
  mm(x, w, relu) {
    const rows = x.data.length / x.cols,
      n = w.cols;
    const out = matrix(rows * n, n),
      o = out.data,
      b = w.data;
    for (let r = 0; r < rows; r++)
      for (let k = 0; k < x.cols; k++) {
        const v = x.data[r * x.cols + k]!;
        for (let j = 0; j < n; j++) o[r * n + j] = o[r * n + j]! + v * b[k * n + j]!;
      }
    if (relu) for (let i = 0; i < o.length; i++) o[i] = Math.max(0, o[i]!);
    return out;
  },
  sum({ data, cols }) {
    const out = matrix(data.length / cols, 1);
    for (let i = 0; i < data.length; i++) out.data[Math.floor(i / cols)]! += data[i]!;
    return out;
  },
  softmax({ data, cols }) {
    const out = matrix(data.length, cols);
    for (let i = 0; i < data.length; i += cols) {
      let max = -Infinity,
        sum = 0;
      for (let j = i; j < i + cols; j++) max = Math.max(max, data[j]!);
      for (let j = i; j < i + cols; j++) sum += out.data[j] = Math.exp(data[j]! - max);
      for (let j = i; j < i + cols; j++) out.data[j]! /= sum;
    }
    return out;
  },
  norm({ data, cols }, w, b) {
    const out = matrix(data.length, cols);
    for (let i = 0; i < data.length; i += cols) {
      let mean = 0,
        variance = 0;
      for (let j = 0; j < cols; j++) mean += data[i + j]! / cols;
      for (let j = 0; j < cols; j++) variance += (data[i + j]! - mean) ** 2 / cols;
      for (let j = 0; j < cols; j++)
        out.data[i + j] = ((data[i + j]! - mean) / Math.sqrt(variance + 1e-5)) * w.data[j]! + b.data[j]!;
    }
    return out;
  },
  attention(q, k, v) {
    const rows = q.data.length / q.cols,
      out = matrix(q.data.length, q.cols);
    for (let h = 0; h < q.cols; h += 64) {
      const scores = matrix(rows * rows, rows);
      for (let i = 0; i < rows; i++)
        for (let j = 0; j < rows; j++) {
          let dot = 0;
          for (let z = 0; z < 64; z++) dot += q.data[i * q.cols + h + z]! * k.data[j * q.cols + h + z]!;
          scores.data[i * rows + j] = dot / 8;
        }
      const p = cpu.softmax(scores).data;
      for (let i = 0; i < rows; i++)
        for (let j = 0; j < rows; j++) {
          const prob = p[i * rows + j]!;
          for (let z = 0; z < 64; z++) out.data[i * q.cols + h + z]! += prob * v.data[j * q.cols + h + z]!;
        }
    }
    return out;
  },
};
export function reference(name: Case, inputs: ReturnType<typeof fixture>) {
  return forward(
    name,
    cpu,
    inputs.map((x) => ({ cols: x.shape.at(-1)!, data: Float64Array.from(x.data) })),
  ).data;
}
