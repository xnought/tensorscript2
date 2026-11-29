export {
  initWebGPU,
  getContext,
  setContext,
  type InitOptions,
  type RuntimeContext,
} from "./runtime/device.js";
export { BufferPool, type PoolStats, type ManagedBuffer } from "./runtime/bufferPool.js";
export { Executor, type ExecutorStats, type BatchResult } from "./runtime/executor.js";
export { Op, UOps, numel, shapesEqual, clearUOpCache, type UOp, type DType } from "./ir/uop.js";
export {
  compileKernelIR,
  optimizeKernelIR,
  lowerKernelIRToWGSL,
  formatKernelIR,
  type KernelIR,
  type CompiledKernelIR,
  type KPassName,
} from "./ir/kernelIr.js";
export { scheduleGraph, type KernelPlan, type SchedulePlan } from "./compiler/scheduler.js";
export { estimateKernel, type KernelEstimate } from "./compiler/estimates.js";
export { compileKernelToWGSL, type CompiledKernel, type KernelConfig } from "./compiler/wgsl.js";
export {
  autotuneKernel,
  registerKernelOverride,
  clearKernelOverrides,
  clearAutotuneCache,
  getKernelStructuralKey,
  type KernelOverride,
} from "./compiler/autotune.js";
export { evalUOpCPU, evalUOpCPU64 } from "./compiler/cpuRef.js";
export { Tensor, tidy, tidyAsync, getLiveBufferCount, type RealizeInfo } from "./tensor.js";
export { jit, type JitKernelSummary, type JitRunResult } from "./jit.js";
export { grad, gradUOps } from "./autograd.js";
export { sgdStep, adamStep, valueAndGrad, type AdamState } from "./nn/optim.js";
export {
  Splat3DTrainer,
  renderSplats3DJit,
  makeOrbitCamera,
  raytraceScene3D,
  computeDepthOrderMask,
  type Camera3D,
  type Splat3DConfig,
  type Splat3DStepResult,
} from "./examples/splatting3d.js";
export {
  buildTrainingViews,
  FastSplat3DTrainer,
  type FastSplat3DConfig,
  type KernelInspectEntry,
  type KernelInspectionData,
  type RealPhotoDataset,
  type RealPhotoView,
  type TrainingViewSpec,
} from "./examples/fastSplat3d.js";
export {
  LlmEngine,
  type LlmKernelEntry,
  type LlmModelConfig,
  type LlmTokenTrace,
} from "./llm/engine.js";
export {
  parseGguf,
  parseGgufFromSource,
  createMemoryGgufSource,
  createUrlGgufSource,
  GgmlType,
  type GgufFile,
  type GgufSource,
  type GgufTensorInfo,
} from "./llm/gguf.js";
export { GgufTokenizer, type ChatMessage } from "./llm/tokenizer.js";
